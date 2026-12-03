"""Inputs: request_json, repo_path, annual, tolerance_K. Outputs: summary, candidate_m."""
import json
import runpy
import subprocess
from pathlib import Path

repo = Path(str(repo_path))
backend_python = runpy.run_path(str(repo / 'grasshopper/components/ground_run.py'))['backend_python']
screen = repo / 'grasshopper/screen_depth.py'
settings = {
    'request': json.loads(str(request_json)),
    'annual': bool(annual),
    'tolerance': 0.1 if tolerance_K is None else float(tolerance_K),
}
result = subprocess.run(
    [backend_python(str(repo)), '-E', str(screen)],
    input=json.dumps(settings), capture_output=True, text=True,
)
if result.returncode:
    raise RuntimeError(result.stderr.strip())

values = json.loads(result.stdout)
candidate_m = values['combined_soil_depth_m']
candidate = 'beyond 15 m search grid' if candidate_m is None else f'{candidate_m:.2f} m'
summary = (
    f"{values['window']} | {values['period_hours']} hourly samples | "
    f"{values['tolerance_K']:g} K bound\n"
    f"24-hour soil penetration depth: {values['daily_soil_penetration_m']:.3f} m\n"
    f"Screened soil depth (both bounds): {candidate}\n"
    f"Selected CondFD soil depth: {values['selected_soil_depth_m']:.2f} m\n"
    "Periodic screening only. Confirm depth and initialization in CondFD."
)
