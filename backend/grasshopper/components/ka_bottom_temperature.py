"""Fit the annual Kusuda–Achenbach model and sample it at the bottom boundary."""
import calendar
import csv
from datetime import date, datetime, timedelta
import json
import math
import re


YEAR = 365
OMEGA = 2 * math.pi / YEAR
DEFAULT_ALPHA = 1e-6


def ground_records(header):
    records = {}
    for start in range(2, len(header) - 15, 16):
        try:
            depth = float(header[start])
            values = [float(v) for v in header[start + 4:start + 16]]
        except ValueError:
            continue
        if math.isfinite(depth) and depth >= 0 and all(-100 <= v <= 100 and v != 99.9 for v in values):
            records[depth] = values
    return records


def weather_data(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as source:
        rows = csv.reader(source)
        header = [next(rows, []) for _ in range(8)]
        if not header[0] or header[0][0].strip().upper() != "LOCATION":
            raise ValueError("Connect an EnergyPlus EPW file.")
        ground = next((row for row in header if row and row[0].strip().upper() == "GROUND TEMPERATURES"), [])
        records = ground_records(ground)
        if records:
            return records, "EPW monthly ground temperatures"

        # Use all valid records in each month. Keep leap-day samples out of the 365-day model.
        days = {}
        for row in rows:
            try:
                month, day, hour = map(int, row[1:4])
                when = date(2025, month, day)
                dry_bulb = float(row[6])
            except (ValueError, IndexError):
                continue
            if 1 <= hour <= 24 and -70 <= dry_bulb <= 70:
                days.setdefault(when, {}).setdefault(hour, []).append(dry_bulb)
        monthly = [[] for _ in range(12)]
        for when, hours in days.items():
            daily = [sum(values) / len(values) for values in hours.values()]
            monthly[when.month - 1].append(sum(daily) / len(daily))
        if any(len(values) < calendar.monthrange(2025, month)[1] * 0.9
               for month, values in enumerate(monthly, 1)) or any(
                   len(hours) < 22 for hours in days.values()):
            raise ValueError("No usable ground records. The dry-bulb fallback needs near-complete daily and monthly coverage.")
        return {0.0: [sum(values) / len(values) for values in monthly]}, "Dry-bulb proxy for surface temperature"


def fit_at_alpha(records, alpha):
    rows = []
    for depth, values in records.items():
        shift = depth * math.sqrt(math.pi / (YEAR * 86400 * alpha))
        start = 0
        for month, observed in enumerate(values, 1):
            duration = calendar.monthrange(2025, month)[1]
            half_angle = OMEGA * duration / 2
            scale = math.exp(-shift) * math.sin(half_angle) / half_angle
            angle = OMEGA * (start + duration / 2) - shift
            rows.append((scale * math.cos(angle), scale * math.sin(angle), observed))
            start += duration

    n = len(rows)
    x_mean, y_mean, t_mean = (sum(column) / n for column in zip(*rows))
    centered = [(x - x_mean, y - y_mean, t - t_mean) for x, y, t in rows]
    xx = sum(x*x for x, y, t in centered)
    yy = sum(y*y for x, y, t in centered)
    xy = sum(x*y for x, y, t in centered)
    xt = sum(x*t for x, y, t in centered)
    yt = sum(y*t for x, y, t in centered)
    det = xx*yy - xy*xy
    if det < 1e-24:
        return math.inf, None
    a = (xt*yy - yt*xy) / det
    b = (yt*xx - xt*xy) / det
    mean = t_mean - a*x_mean - b*y_mean
    mse = sum((mean + a*x + b*y - t)**2 for x, y, t in rows) / n
    return mse, (mean, a, b)


def estimate(path, depth, period=None, alpha=None):
    depth = float(depth)
    if not math.isfinite(depth) or depth < 0:
        raise ValueError("Bottom depth must be finite and nonnegative (meters).")
    records, source = weather_data(path)
    if alpha is not None:
        alpha = float(alpha)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Diffusivity must be finite and positive (m²/s).")
        alpha_source = "input"
    elif len(records) > 1:
        lower, upper = math.log(1e-8), math.log(1e-4)
        low, high = lower, upper
        for _ in range(5):
            step = (high - low) / 120
            grid = [low + i * step for i in range(121)]
            best = min(grid, key=lambda value: fit_at_alpha(records, math.exp(value))[0])
            low, high = max(lower, best - step), min(upper, best + step)
        alpha = math.exp(best)
        alpha_source = "joint fit"
        if min(best - lower, upper - best) < 1e-6:
            alpha_source += " at search bound; check site diffusivity"
        if all(max(values) - min(values) < 0.01 for values in records.values()):
            alpha, alpha_source = DEFAULT_ALPHA, "assumed; seasonal signal is negligible"
    else:
        alpha, alpha_source = DEFAULT_ALPHA, "assumed; supply site diffusivity if known"

    mse, coefficients = fit_at_alpha(records, alpha)
    if coefficients is None:
        raise ValueError("The selected diffusivity attenuates the ground records too strongly to fit.")
    mean, a, b = coefficients
    amplitude = math.hypot(a, b)
    phase = (math.atan2(-b, -a) / OMEGA) % YEAR if amplitude > 1e-9 else 0.0
    parameters = dict(mean_surface_C=mean, amplitude_surface_K=amplitude,
                      phase_days=phase, diffusivity_m2_s=alpha)
    start, end = date(2025, 1, 1), date(2025, 12, 31)
    if period is not None:
        match = re.fullmatch(r"(\d+)/(\d+) to (\d+)/(\d+) between 0 and 23 @\d+", str(period).strip())
        if not match:
            raise ValueError("Use a whole-day LB Analysis Period (hours 0–23).")
        sm, sd, em, ed = map(int, match.groups())
        start, end = date(2025, sm, sd), date(2025, em, ed)
        if start > end:
            raise ValueError("Choose an Analysis Period within one calendar year.")
    shift = depth * math.sqrt(math.pi / (YEAR * 86400 * alpha))
    start_hour = (start - date(2025, 1, 1)).days * 24
    sample_hours = range(start_hour + 1, start_hour + ((end - start).days + 1) * 24 + 1)
    bottom = [mean - amplitude * math.exp(-shift) * math.cos(OMEGA * (hour/24 - phase) - shift)
              for hour in sample_hours]
    origin = datetime(2025, 1, 1)
    times = [(origin + timedelta(hours=hour)).isoformat(timespec="minutes") for hour in sample_hours]
    summary = (f"{source} | annual harmonic RMSE {math.sqrt(mse):.3f} K\n"
               f"Diffusivity {alpha:.4g} m²/s ({alpha_source})\n"
               f"{len(bottom)} hourly end-of-hour temperatures at {depth:g} m | "
               f"{min(bottom):.2f} to {max(bottom):.2f} °C")
    if source.startswith("Dry"):
        summary += "\nWeather-only estimate using dry-bulb as a surface proxy; no ground calibration."
    return json.dumps(parameters), bottom, times, summary


if "epw" in globals() and epw is not None and bottom_depth_m is not None:
    ka_json, bottom_C, hour_end, summary = estimate(
        str(epw), bottom_depth_m, analysis_period, diffusivity_m2_s)
