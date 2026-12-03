"""Run the periodic layered depth screen for a Grasshopper ground request."""
import json
import sys
from datetime import date, timedelta
from math import pi
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weather_depth import load_weather
from weather_layered_depth import screen_layered


def calculate(request, annual=False, tolerance=0.1):
    soil = request['soil_layers']
    pavement = request.get('pavement_layers', [])
    if len(soil) != 1:
        raise ValueError('Depth screening requires one homogeneous soil layer')
    if not 0 < tolerance < float('inf'):
        raise ValueError('Enter a positive screening tolerance in K')
    weather, metadata = load_weather(request['epw'], 5)
    if metadata['format'] != 'EPW' or metadata['samples'] != 8760:
        raise ValueError('Depth screening requires a full nonleap hourly EPW')
    albedo = float(request.get('albedo', 0.3))
    if not 0 <= albedo <= 1:
        raise ValueError('Albedo must be between zero and one')
    forcing = 15 * weather['air_C'] + 5 * weather['sky_C'] + (1 - albedo) * weather['solar_W_m2']
    window = 'Full year'
    if not annual and request.get('screen_selected_dates'):
        origin = date(2025, 1, 1)
        start = date(2025, *request['run_start'])
        end = date(2025, *request['run_end'])
        forcing = forcing[(start - origin).days * 24:(end + timedelta(days=1) - origin).days * 24]
        window = f'{start:%b %d}–{end:%b %d}'
    elif not annual:
        forcing = forcing[181 * 24:243 * 24]
        window = 'July-August'
    summary, _, _ = screen_layered(forcing, soil[0], pavement, tolerance=tolerance)
    summary['window'] = window
    summary['selected_soil_depth_m'] = soil[0]['thickness_m']
    summary['daily_soil_penetration_m'] = (
        soil[0]['k_W_mK'] * 86400 / (pi * soil[0]['rho_kg_m3'] * soil[0]['cp_J_kgK'])
    ) ** 0.5
    return summary


if __name__ == '__main__':
    data = json.load(sys.stdin)
    print(json.dumps(calculate(data['request'], data['annual'], data['tolerance'])))
