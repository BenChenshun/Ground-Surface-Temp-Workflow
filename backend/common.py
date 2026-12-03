"""Shared inputs and reporting. SI units throughout; depth is positive downwards."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    cfg = json.loads(Path(path or HERE / "config.json").read_text())
    f = cfg["forcing"]
    if not 0 <= f["albedo"] <= 1:
        raise ValueError("albedo must be in [0,1]")
    if cfg["period_hours"] != 24:
        raise ValueError("The paired EnergyPlus design-day test requires a 24-hour period")
    if f["h_convection_W_m2K"] <= 0 or f["h_longwave_linearized_W_m2K"] < 0:
        raise ValueError("Invalid surface heat-transfer coefficients")
    for name in cfg["cases"]:
        layers, bottom = case_inputs(cfg, name)
        for m in layers:
            if any(m[k] <= 0 for k in ("thickness_m", "k_W_mK", "rho_kg_m3", "cp_J_kgK")):
                raise ValueError("All material properties must be positive")
        if bottom["kind"] not in ("adiabatic", "robin", "dirichlet"):
            raise ValueError("bottom kind must be adiabatic, robin or dirichlet")
        if bottom["kind"] == "robin" and bottom["h_W_m2K"] <= 0:
            raise ValueError("Robin coefficient must be positive")
    return cfg


def case_inputs(cfg, name):
    case = cfg["cases"][name]
    layers = []
    for item in case["layers"]:
        m = dict(cfg["materials"][item["material"]])
        m.update({k: v for k, v in item.items() if k != "material"})
        m["name"] = item["material"]
        layers.append(m)
    bottom = dict(case["bottom"])
    if 'temperature_model' in bottom:
        from ground_temperature import reference_temperature
        if bottom['kind'] != 'dirichlet':
            raise ValueError('Kusuda–Achenbach currently requires a Dirichlet bottom target')
        bottom['temperature_C'] = reference_temperature(bottom['temperature_model'],sum(m['thickness_m'] for m in layers))
    return layers, bottom


def phasor(signal, period=24):
    """signal(t) = mean + Re(phasor * exp(i omega t))."""
    return signal["amplitude"] * np.exp(-2j * np.pi * signal["peak_hour"] / period)


def forcing_coefficients(cfg):
    f = cfg["forcing"]
    a, hc, hr = f["albedo"], f["h_convection_W_m2K"], f["h_longwave_linearized_W_m2K"]
    terms = [(1-a, f["solar_W_m2"]), (hc, f["air_C"]), (hr, f["sky_C"])]
    return hc + hr, sum(w*s["mean"] for w, s in terms), sum(w*phasor(s) for w, s in terms)


def forcing(cfg, hours):
    """F(t) in q_top = F(t) - H*T_surface [W/m2]."""
    H, mean, amp = forcing_coefficients(cfg)
    return mean + np.real(amp * np.exp(2j*np.pi*np.asarray(hours)/24))


def write_csv(path, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def harmonic_stats(hours, values):
    """Least-squares first harmonic, robust to end-of-step timestamps."""
    h = np.asarray(hours)
    X = np.column_stack([np.ones(len(h)), np.cos(2*np.pi*h/24), np.sin(2*np.pi*h/24)])
    mean, c, s = np.linalg.lstsq(X, values, rcond=None)[0]
    return {"mean_C": float(mean), "amplitude_K": float(np.hypot(c, s)),
            "peak_hour": float((np.arctan2(s, c)*24/(2*np.pi)) % 24)}


def svg_plot(path, hours, series, title):
    """Dependency-free static plot of computed series, not an illustrative drawing."""
    from html import escape
    colors = ["#007e87", "#d05a26", "#69549b"]
    lo = min(float(np.min(v)) for v in series.values()) - 1
    hi = max(float(np.max(v)) for v in series.values()) + 1
    if hi-lo < 2:
        hi = lo+2
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540">',
             '<rect width="1000" height="540" fill="white"/>',
             f'<text x="75" y="35" font-family="sans-serif" font-size="22">{escape(title)}</text>']
    for y in np.linspace(lo, hi, 6):
        py = 440 - (y-lo)/(hi-lo)*360
        parts += [f'<path d="M75 {py} H955" stroke="#ddd"/>', f'<text x="15" y="{py+5}" font-family="sans-serif" font-size="15">{y:.1f}</text>']
    for h in range(0, 25, 3):
        x = 75+h/24*880
        parts.append(f'<text x="{x-5}" y="468" font-family="sans-serif" font-size="15">{h}</text>')
    parts.append('<text x="75" y="65" font-family="sans-serif" font-size="16">Temperature (°C)</text><text x="430" y="505" font-family="sans-serif" font-size="17">Hour of periodic day</text>')
    for j, (label, vals) in enumerate(series.items()):
        pts = " ".join(f"{75+float(h)/24*880:.2f},{440-(float(v)-lo)/(hi-lo)*360:.2f}" for h, v in zip(hours, vals))
        color = colors[j % len(colors)]
        parts += [f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>', f'<text x="{120+j*280}" y="530" fill="{color}" font-family="sans-serif" font-size="16">{escape(label)}</text>']
    Path(path).write_text("\n".join(parts)+"</svg>")
