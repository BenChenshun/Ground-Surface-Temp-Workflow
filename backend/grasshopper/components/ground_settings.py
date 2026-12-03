"""Paste into a Rhino 8 Grasshopper Python 3 component (item access).
Inputs: settings_json, source_model, target_surface, epw, soil_depth_m,
        pavement_depth_m, algorithm, bottom_type, bottom_temperature_C,
        bottom_h_W_m2K, bottom_csv, ka_json, analysis_period, pavement_construction_json
Outputs: request_json, summary
All inputs optional except settings_json (JSON text or JSON file path).
Unconnected overrides must be None. Units are SI; temperature is Celsius.
"""
import json, os, re
from datetime import date

def apply_analysis_period(request, period):
    match = re.fullmatch(r'(\d+)/(\d+) to (\d+)/(\d+) between (\d+) and (\d+) @\d+',
                         str(period).strip())
    if not match:
        raise ValueError('Connect a nonleap LB Analysis Period')
    start_month, start_day, end_month, end_day, start_hour, end_hour = map(int, match.groups())
    if (start_hour, end_hour) != (0, 23):
        raise ValueError('EnergyPlus run periods use whole days. Set LB Analysis Period hours to 0 and 23.')
    start, end = [start_month, start_day], [end_month, end_day]
    if date(2025, *start) > date(2025, *end):
        raise ValueError('Choose an Analysis Period within one calendar year')
    request.update(run_start=start, report_start=start, run_end=end, screen_selected_dates=True)

def configure(settings, overrides):
    if os.path.isfile(settings):
        with open(settings) as f:r=json.load(f)
    else:r=json.loads(settings)
    construction_json = overrides.get('pavement_construction_json')
    if construction_json:
        construction = json.loads(str(construction_json))
        materials = construction.get('materials', [])
        if construction.get('type') != 'OpaqueConstruction' or not materials:
            raise ValueError('Connect an HB Opaque Construction with solid material layers')
        if any(material.get('type') != 'EnergyMaterial' for material in materials):
            raise ValueError('Each pavement layer must be an HB Opaque Material with thermal mass')
        r['pavement_layers'] = [
            {'thickness_m': m['thickness'], 'k_W_mK': m['conductivity'],
             'rho_kg_m3': m['density'], 'cp_J_kgK': m['specific_heat']}
            for m in materials
        ]
        r['albedo'] = 1 - materials[0]['solar_absorptance']
        r['emissivity'] = materials[0]['thermal_absorptance']
    for key in ('source_model','target_surface','epw','algorithm'):
        value=overrides.get(key)
        if value is not None and str(value).strip():r[key]=str(value)
    for key,layerkey in [('soil_depth_m','soil_layers'),('pavement_depth_m','pavement_layers')]:
        value=overrides.get(key)
        if value is None:continue
        if len(r.get(layerkey,[]))!=1:
            raise ValueError(key+' slider requires one layer; edit settings_json for multiple layers')
        if float(value)<=0:raise ValueError(key+' must be positive')
        r[layerkey][0]['thickness_m']=float(value)
    b=r.setdefault('bottom',{})
    kind=overrides.get('bottom_type')
    if kind is not None and str(kind).strip():b['type']=str(kind)
    mapping={'bottom_temperature_C':'temperature_C','bottom_h_W_m2K':'h_W_m2K','bottom_csv':'csv_path'}
    for key,dest in mapping.items():
        value=overrides.get(key)
        if value is not None and str(value).strip():b[dest]=str(value) if key=='bottom_csv' else float(value)
    if b.get('type') == 'kusuda_achenbach' and overrides.get('ka_json'):
        b['parameters']=json.loads(str(overrides['ka_json']))
    # Remove stale parameters when a Value List changes the boundary type.
    allowed={'constant_temperature':['temperature_C','penalty_W_m2K'],'scheduled_temperature':['csv_path','penalty_W_m2K'],'kusuda_achenbach':['parameters','penalty_W_m2K'],'robin':['temperature_C','h_W_m2K'],'adiabatic':[]}
    if b.get('type') not in allowed:raise ValueError('Select a supported bottom_type')
    r['bottom']={k:v for k,v in b.items() if k=='type' or k in allowed[b['type']]}
    period = overrides.get('analysis_period')
    if period is not None:
        apply_analysis_period(r, period)
        if b['type'] == 'kusuda_achenbach':
            r['bottom'].get('parameters', {}).pop('reference_day_of_year', None)
    if b['type'] == 'scheduled_temperature' and not os.path.isfile(r['bottom'].get('csv_path', '')):
        raise ValueError('Connect an existing hourly bottom-temperature CSV file')
    soil=sum(float(x['thickness_m']) for x in r['soil_layers'])
    pavement=sum(float(x['thickness_m']) for x in r.get('pavement_layers',[]))
    summary='Soil: {:.3f} m; pavement: {:.3f} m; total solid: {:.3f} m\nAlgorithm: {}; bottom: {}\nReservoir room height does not set soil depth.'.format(soil,pavement,soil+pavement,r.get('algorithm','CondFD'),b['type'])
    return json.dumps(r,indent=2),summary

if 'settings_json' in globals():
    request_json,summary=configure(str(settings_json),globals())
