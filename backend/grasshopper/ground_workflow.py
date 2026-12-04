"""Patch a Honeybee-exported EnergyPlus 24.2 model without altering its source.

Each designated, load-free ground room is converted to a numerical reservoir.
Native weather solar and longwave stay active at the pavement exterior.
"""
import argparse,copy,csv,hashlib,json,math,re,subprocess,sys
from datetime import date,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from common import load_config
from energyplus_test import build_model,find_energyplus
from ground_temperature import validate as validate_ka, temperature as ka_temperature
PREFIX='PG_'

def number(v,name,lo=None,hi=None):
    v=float(v)
    if not math.isfinite(v) or (lo is not None and v<lo) or (hi is not None and v>hi):raise ValueError('Invalid '+name)
    return v

def validate_request(r):
    r=copy.deepcopy(r)
    for k in ['source_model','epw','soil_layers','bottom']:
        if k not in r:raise ValueError('Missing '+k)
    targets = r.get('target_surfaces', [r.get('target_surface')])
    if (not isinstance(targets, list) or not targets or
            any(not isinstance(target, str) or not target.strip() for target in targets)):
        raise ValueError('Provide one or more exported roof identifiers')
    targets = [target.strip() for target in targets]
    if len({target.casefold() for target in targets}) != len(targets):
        raise ValueError('Target surface identifiers must be unique')
    r['target_surfaces'] = targets
    r['target_surface'] = targets[0]
    for k in ['source_model','epw']:
        r[k]=str(Path(r[k]).expanduser().resolve())
        if not Path(r[k]).is_file():raise ValueError('Missing file: '+r[k])
    with open(r['epw'],newline='',encoding='utf-8-sig') as f:weather=list(csv.reader(f))[8:]
    if len(weather)!=8760:raise ValueError('Provide a full-year hourly nonleap EPW (8760 records)')
    for i,row in enumerate(weather):
        day=date(2025,1,1)+timedelta(days=i//24)
        if len(row)<35 or tuple(map(int,row[1:4]))!=(day.month,day.day,i%24+1):
            raise ValueError('EPW must be consecutive hourly records from Jan 1 through Dec 31')
    if not r['target_surface']:raise ValueError('Select the exported roof surface identifier')
    r.setdefault('pavement_layers',[])
    if not r['soil_layers']:raise ValueError('At least one soil layer is required')
    if len(r['pavement_layers'])+len(r['soil_layers'])>10:raise ValueError('At most ten construction layers')
    for m in r['pavement_layers']+r['soil_layers']:
        for k in ['thickness_m','k_W_mK','rho_kg_m3','cp_J_kgK']:m[k]=number(m[k],k,1e-9)
    r.setdefault('algorithm','CondFD')
    if r['algorithm'] not in ['CondFD','CTF']:raise ValueError('Choose CondFD or CTF')
    r.setdefault('timesteps_per_hour',60)
    if r['timesteps_per_hour'] not in [20,30,60]:raise ValueError('Use 20, 30, or 60 timesteps/hour')
    r.setdefault('space_constant',.5);number(r['space_constant'],'space constant',.1,10)
    r.setdefault('albedo',.3);number(r['albedo'],'albedo',0,1)
    r.setdefault('emissivity',.9);number(r['emissivity'],'emissivity',.01,1)
    r.setdefault('outside_convection','native')
    if r['outside_convection'] not in ['native','fixed']:raise ValueError('outside_convection must be native or fixed')
    r.setdefault('outside_h_W_m2K',15);number(r['outside_h_W_m2K'],'outside coefficient',.01,1000)
    r.setdefault('warmup_days',30)
    if int(r['warmup_days'])!=r['warmup_days'] or not 1<=r['warmup_days']<=1000:raise ValueError('Invalid warmup days')
    r.setdefault('run_start',[1,1]);r.setdefault('run_end',[8,31]);r.setdefault('report_start',[7,1])
    start,end,report=[date(2025,*r[k]) for k in ['run_start','run_end','report_start']]
    if not start<=report<=end:raise ValueError('Require run_start <= report_start <= run_end in one nonleap year')
    r.setdefault('bottom_tolerance_K',.01);number(r['bottom_tolerance_K'],'bottom tolerance',1e-7,1)
    r.setdefault('flux_tolerance_W_m2',.02);number(r['flux_tolerance_W_m2'],'flux tolerance',1e-8,1)
    b=r['bottom'];kind=b.get('type')
    if kind not in ['constant_temperature','scheduled_temperature','kusuda_achenbach','robin','adiabatic']:raise ValueError('Unknown bottom type')
    if kind in ['constant_temperature','robin']:b['temperature_C']=number(b['temperature_C'],'bottom temperature',-50,60)
    if kind=='robin':b['h_W_m2K']=number(b['h_W_m2K'],'bottom h',1e-6,10000)
    if kind in ['constant_temperature','scheduled_temperature','kusuda_achenbach']:
        b.setdefault('penalty_W_m2K',1e6);number(b['penalty_W_m2K'],'Dirichlet penalty',1000,1e7)
    if kind=='scheduled_temperature':
        p=Path(b['csv_path']).expanduser().resolve()
        with p.open(newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=8760 or 'temperature_C' not in rows[0]:raise ValueError('Bottom CSV needs header temperature_C and 8760 hourly values from Jan 1; no leap year')
        for row in rows:number(row['temperature_C'],'schedule temperature',-50,60)
        b['csv_path']=str(p)
    if kind=='kusuda_achenbach':
        m=b['parameters'];m['type']='kusuda_achenbach';m.setdefault('reference_day_of_year',report.timetuple().tm_yday);validate_ka(m)
    return r

def rename(obj,names):
    if isinstance(obj,str):return names.get(obj,obj)
    if isinstance(obj,list):return [rename(v,names) for v in obj]
    if isinstance(obj,dict):return {names.get(k,k):rename(v,names) for k,v in obj.items()}
    return obj

def owner_targets(model,zone):
    owners={zone.lower()}
    spaces={k.lower() for k,v in model.get('Space',{}).items() if v.get('zone_name','').lower()==zone.lower()};owners|=spaces
    # Include all list names containing this zone or its spaces.
    for typ in ['ZoneList','SpaceList']:
        for k,v in model.get(typ,{}).items():
            if any(x.lower() in owners for x in string_values(v)):owners.add(k.lower())
    return owners

def string_values(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,dict):
        for v in obj.values():yield from string_values(v)
    elif isinstance(obj,list):
        for v in obj:yield from string_values(v)

def prepare_model(source,r):
    model=copy.deepcopy(source)
    version=list(model.get('Version',{}).values())
    if len(version)!=1 or version[0].get('version_identifier')!='24.2':raise ValueError('Export EnergyPlus 24.2 first; automatic version transition is not performed')
    if any(k.upper().startswith(PREFIX) for objects in model.values() if isinstance(objects,dict) for k in objects):raise ValueError('Model already has PG_ objects; select the unmodified Honeybee export')
    targets = r.get('target_surfaces') or [r['target_surface']]
    patches = [_apply_patch(model, r, target, PREFIX if i == 0 else f'PG_P{i+1}_')
               for i, target in enumerate(targets)]
    if len(patches) == 1:
        return model, patches[0]

    # UTCI consumes the hourly outside temperatures of the whole HB model.
    # The boundary audit still uses timestep inside-face and reservoir outputs.
    variables = model['Output:Variable']
    outside = 'Surface Outside Face Temperature'
    for name in list(variables):
        if variables[name].get('variable_name', '').casefold() == outside.casefold():
            del variables[name]
    variables[PREFIX+'UTCI_outside_temperature'] = {
        'key_value': '*', 'variable_name': outside, 'reporting_frequency': 'Hourly'}
    return model, {'target_surfaces': [patch['target_surface'] for patch in patches],
                   'patches': patches, 'algorithm': r['algorithm'], 'bottom_type': r['bottom']['type']}


def _apply_patch(model, r, target, prefix):
    surfaces=model.get('BuildingSurface:Detailed',{})
    keys=[k for k in surfaces if k.lower()==target.lower()]
    if len(keys)!=1:raise ValueError('Target surface not found: '+target+'; use inspect to list exported names')
    roof=keys[0];zone=surfaces[roof]['zone_name'];owners=owner_targets(model,zone)
    selected={k for k,v in surfaces.items() if v.get('zone_name','').lower()==zone.lower()}
    roofs=[k for k in selected if surfaces[k]['surface_type'].lower() in ['roof','ceiling']]
    if roofs!=[roof]:raise ValueError('Select a dedicated ground room with exactly one roof')
    if surfaces[roof]['outside_boundary_condition'].lower()!='outdoors':raise ValueError('Ground roof must face Outdoors')
    zs=[v['vertex_z_coordinate'] for v in surfaces[roof]['vertices']]
    if max(zs)-min(zs)>1e-6:raise ValueError('This first workflow supports horizontal ground surfaces only')
    for k in selected:
        if k!=roof and surfaces[k]['outside_boundary_condition'].lower() not in ['ground','adiabatic']:
            raise ValueError('Ground room walls/floor must be Ground or Adiabatic, not interzone surfaces')
    for v in model.get('FenestrationSurface:Detailed',{}).values():
        if v.get('building_surface_name','').lower() in {k.lower() for k in selected}:raise ValueError('Ground room must not contain windows/doors')
    forbidden=['People','Lights','ElectricEquipment','GasEquipment','OtherEquipment','HotWaterEquipment','SteamEquipment','InternalMass']
    for typ,objects in model.items():
        is_load=typ in forbidden or typ.startswith(('ZoneHVAC:EquipmentConnections','ZoneControl:','ZoneInfiltration:','ZoneVentilation:','ZoneMixing','ZoneCrossMixing','ZoneAirMassFlowConservation','AirflowNetwork:MultiZone:Zone','SpaceHVAC:'))
        if is_load:
            for k,v in objects.items():
                if owners.intersection(x.lower() for x in string_values(v)):raise ValueError('Target room must be load-free and unconditioned: '+typ+' '+k)
    for typ in ['SurfaceProperty:ConvectionCoefficients:MultipleSurface','SurfaceProperty:HeatTransferAlgorithm:MultipleSurface','SurfaceProperty:HeatTransferAlgorithm:SurfaceList','SurfaceProperty:HeatTransferAlgorithm:Construction']:
        if model.get(typ):raise ValueError('Resolve existing grouped surface overrides before patching: '+typ)
    for typ,objects in model.items():
        if typ.startswith('SurfaceProperty:') and typ not in ['SurfaceProperty:ConvectionCoefficients','SurfaceProperty:HeatTransferAlgorithm']:
            for k,v in objects.items():
                if roof.lower() in [x.lower() for x in string_values(v)]:raise ValueError('Unsupported existing roof override: '+typ+' '+k)
    for obj in model.get('EnergyManagementSystem:Actuator',{}).values():
        if obj.get('actuated_component_unique_name','').lower() in owners|{roof.lower()}:
            raise ValueError('Remove pre-existing EMS actuators on the ground room or roof')
    # Remove only overrides attached to this roof; other surfaces are preserved.
    for typ in ['SurfaceProperty:ConvectionCoefficients','SurfaceProperty:HeatTransferAlgorithm']:
        for k in list(model.get(typ,{})):
            if model[typ][k].get('surface_name','').lower()==roof.lower():del model[typ][k]
    cfg=load_config(ROOT/'examples/soil_only/combined_forcing.json');cfg['materials']={};layers=[]
    for i,m in enumerate(r['pavement_layers']+r['soil_layers']):
        name='layer'+str(i+1);cfg['materials'][name]=m;layers.append({'material':name})
    b=r['bottom'];kind=b['type']
    bottom={'kind':'adiabatic' if kind=='adiabatic' else 'robin' if kind=='robin' else 'dirichlet','temperature_C':b.get('temperature_C',20)}
    if kind=='robin':bottom['h_W_m2K']=b['h_W_m2K']
    if kind=='kusuda_achenbach':bottom['temperature_model']=b['parameters']
    cfg['cases']={'ground':{'layers':layers,'bottom':bottom}}
    cfg['forcing'].update(albedo=r['albedo'],h_convection_W_m2K=r['outside_h_W_m2K'])
    cfg['energyplus'].update(heat_balance_algorithm='ConductionFiniteDifference' if r['algorithm']=='CondFD' else 'ConductionTransferFunction',warmup_days=r['warmup_days'],timesteps_per_hour=r['timesteps_per_hour'],space_discretization_constant=r['space_constant'],weather_emissivity=r['emissivity'],dirichlet_penalty_W_m2K=b.get('penalty_W_m2K',1e6),weather_begin_month=r['run_start'][0],weather_begin_day=r['run_start'][1],weather_end_month=r['run_end'][0],weather_end_day=r['run_end'][1])
    template=build_model(cfg,'ground','weather')
    names={k:prefix+k.replace(' ','_') for objects in template.values() for k in objects if k not in template and k not in ['Outside','Inside']}
    names.update({n:prefix+n for n in ['SUPPLY_NODE','ZONE_NODE','RETURN_NODE']})
    names['PAVEMENT']=roof;names['RESERVOIR']=zone
    t={typ:rename(objects,names) for typ,objects in template.items()}
    for program in t.get('EnergyManagementSystem:Program',{}).values():
        for line in program['lines']:
            line['program_line']=re.sub(r'\bKA_[A-Z_]+\b',lambda m:prefix+m.group(0),line['program_line'])
    # Use a per-surface algorithm; global conduction algorithm of other rooms stays intact.
    global_hb=model.setdefault('HeatBalanceAlgorithm',{'Heat balance':{'algorithm':'ConductionTransferFunction'}})
    if len(global_hb)!=1:raise ValueError('Expected a single global HeatBalanceAlgorithm')
    hb=next(iter(global_hb.values()));hb['minimum_surface_convection_heat_transfer_coefficient_value']=1e-6;hb['maximum_surface_convection_heat_transfer_coefficient_value']=max(float(hb.get('maximum_surface_convection_heat_transfer_coefficient_value',1000)),b.get('penalty_W_m2K',1e6),b.get('h_W_m2K',0))
    skip={'Version','Building','HeatBalanceAlgorithm','SurfaceConvectionAlgorithm:Inside','SurfaceConvectionAlgorithm:Outside','GlobalGeometryRules','Zone','BuildingSurface:Detailed','HeatBalanceSettings:ConductionFiniteDifference','RunPeriod','SimulationControl','Timestep'}
    for typ,objects in t.items():
        if typ in {'Output:VariableDictionary','Output:EnergyManagementSystem'}:
            model.setdefault(typ, objects)
        elif typ not in skip:
            model.setdefault(typ,{}).update(objects)
    model.setdefault('SurfaceProperty:HeatTransferAlgorithm',{})[prefix+'Ground_algorithm']={'surface_name':roof,'algorithm':cfg['energyplus']['heat_balance_algorithm']}
    if r['algorithm']=='CondFD':model['HeatBalanceSettings:ConductionFiniteDifference']=t['HeatBalanceSettings:ConductionFiniteDifference']
    model['Timestep']=t['Timestep'];model['SimulationControl']=t['SimulationControl'];model['RunPeriod']=t['RunPeriod']
    for period in model['RunPeriod'].values():period.update(begin_year=2025,end_year=2025,day_of_week_for_start_day=date(2025,*r['run_start']).strftime('%A'))
    for building in model['Building'].values():
        building.update(maximum_number_of_warmup_days=r['warmup_days'],minimum_number_of_warmup_days=r['warmup_days'])
    roofobj=surfaces[roof];roofobj.update(construction_name=names['PAVEMENT_COLUMN'],sun_exposure='SunExposed',wind_exposure='WindExposed')
    for k in selected:
        if k!=roof:surfaces[k].update(outside_boundary_condition='Adiabatic',outside_boundary_condition_object='',construction_name=names['DUMMY_CONSTRUCTION'],sun_exposure='NoSun',wind_exposure='NoWind')
    model['Material'][names['DUMMY_MATERIAL']]['thermal_absorptance']=1e-5
    film=model['SurfaceProperty:ConvectionCoefficients'][names['Pavement film coefficients']]
    if r['outside_convection']=='native':
        for k in list(film):
            if k.startswith('convection_coefficient_2'):del film[k]
    if kind=='scheduled_temperature':
        schedule=names['DEEP_TEMPERATURE']
        source_schedule=PREFIX+'Bottom_file_source'
        model.setdefault('Schedule:File',{})[source_schedule]={'file_name':'bottom_temperature.csv','column_number':1,'rows_to_skip_at_top':1,'number_of_hours_of_data':8760,'column_separator':'Comma','interpolate_to_timestep':'No','minutes_per_item':60}
        with open(b['csv_path'],newline='') as f:annual=[float(x['temperature_C']) for x in csv.DictReader(f)]
        start_index=(date(2025,*r['run_start']).timetuple().tm_yday-1)*24
        model.setdefault('EnergyManagementSystem:Sensor',{})[prefix+'FILE_VALUE']={'output_variable_or_output_meter_index_key_name':source_schedule,'output_variable_or_output_meter_name':'Schedule Value'}
        model.setdefault('EnergyManagementSystem:Actuator',{})[prefix+'FILE_TARGET']={'actuated_component_unique_name':schedule,'actuated_component_type':'Schedule:Constant','actuated_component_control_type':'Schedule Value'}
        lines=['IF WarmupFlag == 1',f'SET {prefix}FILE_TARGET = {annual[start_index]:.15g}','ELSE',f'SET {prefix}FILE_TARGET = {prefix}FILE_VALUE','ENDIF']
        model.setdefault('EnergyManagementSystem:Program',{})[prefix+'FILE_BOUNDARY']={'lines':[{'program_line':x} for x in lines]}
        model.setdefault('EnergyManagementSystem:ProgramCallingManager',{})[prefix+'File_manager']={'energyplus_model_calling_point':'BeginZoneTimestepBeforeInitHeatBalance','programs':[{'program_name':prefix+'FILE_BOUNDARY'}]}
    model['Output:SQLite']={PREFIX+'SQLite':{'option_type':'SimpleAndTabular'}}
    model.setdefault('Output:Variable',{})[prefix+'Bottom_conduction']={'key_value':roof,'variable_name':'Surface Inside Face Conduction Heat Transfer Rate per Area','reporting_frequency':'Timestep'}
    manifest={'target_surface':roof,'target_zone':zone,'soil_depth_m':sum(m['thickness_m'] for m in r['soil_layers']),'pavement_depth_m':sum(m['thickness_m'] for m in r['pavement_layers']), 'total_solid_depth_m':sum(m['thickness_m'] for m in r['pavement_layers']+r['soil_layers']), 'algorithm':r['algorithm'],'algorithm_scope':'selected pavement surface only','bottom_type':kind,'bottom_schedule':names['DEEP_TEMPERATURE'],'h_bottom_W_m2K':film['convection_coefficient_1'],'construction':names['PAVEMENT_COLUMN'], 'warnings':['Fictitious room geometry is unchanged; solid-domain depth is the roof construction thickness.','Bottom conditions are finite-film approximations with suppressed interior radiation; verify the actual temperature/flux audit.','Timestep, run period, warmup, convection coefficient limits and CondFD discretization settings are model-wide. Other existing CondFD surfaces share the settings.','Weather spinup starts at run_start; repeated warmup days alone do not establish a seasonal soil profile.','This workflow adds numerical reservoir HVAC. Do not interpret its energy as building loads.','Native exterior convection and radiation differ from the simplified analytical screening assumptions.','Kusuda–Achenbach parameters and scheduled temperatures require independent site/depth justification.']}
    manifest['algorithm_override'] = prefix+'Ground_algorithm'
    return manifest

def audit_model(model,r,manifest):
    if 'patches' in manifest:
        patches = {patch['target_surface']: audit_model(model,r,patch) for patch in manifest['patches']}
        return {'patches': patches, 'all_checks_pass': all(p['all_checks_pass'] for p in patches.values())}
    construction=model['Construction'][manifest['construction']]
    ordered=[construction['outside_layer']]+[construction['layer_'+str(i)] for i in range(2,11) if 'layer_'+str(i) in construction]
    mats=[model['Material'][k] for k in ordered]
    depth=sum(m['thickness'] for m in mats)
    checks={'solid_depth_matches':abs(depth-manifest['total_solid_depth_m'])<1e-10,
            'surface_algorithm_matches':model['SurfaceProperty:HeatTransferAlgorithm'][manifest.get('algorithm_override', PREFIX+'Ground_algorithm')]['algorithm']==('ConductionFiniteDifference' if r['algorithm']=='CondFD' else 'ConductionTransferFunction'),
            'exterior_albedo_matches':abs(1-mats[0]['solar_absorptance']-r['albedo'])<1e-10,
            'exterior_emissivity_matches':abs(mats[0]['thermal_absorptance']-r['emissivity'])<1e-10,
            'inside_emissivity_suppressed':mats[-1]['thermal_absorptance']<=1e-5}
    result={'construction_depth_m':depth,'materials_outside_to_inside':dict(zip(ordered,mats)),'checks':checks,'all_checks_pass':all(checks.values())}
    if not result['all_checks_pass']:raise RuntimeError('Generated construction audit failed')
    return result

def read_source(path,exe,out):
    path=Path(path)
    if path.suffix.lower()=='.epjson':return json.loads(path.read_text())
    if path.suffix.lower()!='.idf':raise ValueError('source_model must be IDF or epJSON, not OSM/HBJSON')
    conv=out/'conversion';conv.mkdir()
    p=subprocess.run([str(exe),'--convert-only','-d',str(conv),str(path)],capture_output=True,text=True)
    (conv/'console.log').write_text(p.stdout+p.stderr)
    files=list(conv.glob('*.epJSON'))
    if p.returncode or len(files)!=1:raise RuntimeError('IDF conversion failed: '+str(conv))
    return json.loads(files[0].read_text())

def audit_output(out,r,manifest):
    out=Path(out)
    with (out/'run/eplusout.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    multi = 'patches' in manifest
    patches = manifest.get('patches', [manifest])
    with (out/'surface_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        header = ['Date/Time','in_report_window','surface_C','bottom_C','reservoir_C','target_C','bottom_flux_W_m2','reported_inside_conduction_W_m2']
        writer.writerow(['surface_id', *header] if multi else header)
        reports = {patch['target_surface']: _audit_patch(out,r,patch,rows,writer,multi) for patch in patches}
    report = ({'patches': reports, 'all_checks_pass': all(p['all_checks_pass'] for p in reports.values())}
              if multi else next(iter(reports.values())))
    (out/'boundary_audit.json').write_text(json.dumps(report,indent=2))
    return report


def _audit_patch(out,r,manifest,rows,writer,multi):
    if not rows:raise ValueError('EnergyPlus output CSV has no simulation samples')
    def column(key,var,frequency=None):
        match=[k for k in rows[0] if k.upper().startswith((key+':'+var+' [').upper())
               and (frequency is None or k.upper().endswith('('+frequency.upper()+')'))]
        if len(match)!=1:raise ValueError('Audit output missing/ambiguous: '+key+':'+var)
        return match[0]

    roof=manifest['target_surface'];zone=manifest['target_zone'];sch=manifest['bottom_schedule']
    if multi:
        timestep_column = column(sch,'Schedule Value','TimeStep')
        rows = [row for row in rows if row.get(timestep_column) not in (None, '')]
    def v(key,var):
        name = column(key,var,'TimeStep' if multi else None)
        return np.array([float(row[name]) for row in rows])
    target=v(sch,'Schedule Value');tb=v(roof,'Surface Inside Face Temperature');tz=v(zone,'Zone Mean Air Temperature')
    h=v(roof,'Surface Inside Face Convection Heat Transfer Coefficient')
    rad=v(roof,'Surface Inside Face Net Surface Thermal Radiation Heat Gain Rate per Area')
    conduction=v(roof,'Surface Inside Face Conduction Heat Transfer Rate per Area')
    convection=v(roof,'Surface Inside Face Convection Heat Gain Rate per Area')
    q=-convection-rad;kind=r['bottom']['type'];checkmask=np.array([date(2025,*map(int,row['Date/Time'].split()[0].split('/'))) >=date(2025,*r['report_start']) for row in rows])
    if not np.any(checkmask):raise ValueError('No samples in report window')
    # Check schedule against the requested boundary independently of EP output.
    seconds=[]
    for row in rows:
        day,clock=row['Date/Time'].split()
        d=date(2025,*map(int,day.split('/')))
        hh,mm,ss=map(int,clock.split(':'))
        seconds.append((d.timetuple().tm_yday-1)*86400+hh*3600+mm*60+ss)
    seconds=np.asarray(seconds)
    if kind=='kusuda_achenbach':
        requested=ka_temperature(r['bottom']['parameters'],manifest['total_solid_depth_m'],seconds)
    elif kind=='scheduled_temperature':
        with open(r['bottom']['csv_path'],newline='') as f:annual=np.array([float(x['temperature_C']) for x in csv.DictReader(f)])
        requested=annual[np.clip(np.ceil(seconds/3600).astype(int)-1,0,8759)]
    else:requested=np.full(len(rows),r['bottom'].get('temperature_C',20.))
    err=(out/'run/eplusout.err').read_text()
    report={'samples_all':len(rows),'samples_report':int(sum(checkmask)),'max_reservoir_target_error_K':float(max(abs(tz-target))),'max_bottom_target_error_K':float(max(abs(tb-target))),'max_inside_radiation_W_m2':float(max(abs(rad))),'max_bottom_flux_W_m2':float(max(abs(q))),'max_film_error_W_m2K':float(max(abs(h-manifest['h_bottom_W_m2K']))),'max_face_balance_residual_W_m2':float(max(abs(conduction-q))),'max_reported_film_reference_residual_W_m2':float(max(abs(-convection-h*(tb-tz)))),'severe_fatal_count':len(re.findall(r'\*\*\s+(?:Severe|Fatal)\s+\*\*',err))}
    report['max_schedule_request_error_K']=float(max(abs(target-requested)))
    checks={'schedule_matches_request':report['max_schedule_request_error_K']<1e-5,'face_flux_balance':report['max_face_balance_residual_W_m2']<r['flux_tolerance_W_m2'],'no_severe_fatal':report['severe_fatal_count']==0,'film_applied':report['max_film_error_W_m2K']<1e-6,'suppressed_inside_radiation':report['max_inside_radiation_W_m2']<r['flux_tolerance_W_m2'],'reservoir_tracks_target':report['max_reservoir_target_error_K']<r['bottom_tolerance_K']}
    if kind in ['constant_temperature','scheduled_temperature','kusuda_achenbach']:checks['bottom_tracks_target']=report['max_bottom_target_error_K']<r['bottom_tolerance_K']
    elif kind=='adiabatic':checks['negligible_bottom_flux']=report['max_bottom_flux_W_m2']<r['flux_tolerance_W_m2']
    else:
        expected=r['bottom']['h_W_m2K']*(tb-target)
        report['max_robin_flux_residual_W_m2']=float(max(abs(q-expected)))
        checks['robin_flux']=report['max_robin_flux_residual_W_m2']<r['flux_tolerance_W_m2']
    report.update(checks=checks,all_checks_pass=all(checks.values()),note='Boundary enforcement audit, not field validation or proof of seasonal/depth convergence. Flux uses EP reported convection and radiation; timestep-averaged zone temperature can differ from the air reference used in the surface solve.')
    name = column(roof,'Surface Outside Face Temperature','Hourly' if multi else None)
    outside = [row.get(name) for row in rows]
    values = zip([row['Date/Time'] for row in rows],checkmask.astype(int),outside,tb,tz,target,q,conduction)
    if multi:
        report['hourly_surface_samples'] = sum(value not in (None, '') for value in outside)
        expected_hours = 24 * ((date(2025,*r['run_end']) - date(2025,*r['run_start'])).days + 1)
        checks['hourly_surface_coverage'] = report['hourly_surface_samples'] == expected_hours
        report['all_checks_pass'] = all(checks.values())
        writer.writerows((roof, *row) for row in values if row[2] not in (None, ''))
    else:
        writer.writerows(values)
    return report

def execute(request,out,run=False):
    r=validate_request(request);exe,version=find_energyplus(r.get('energyplus'))
    out=Path(out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a new empty output directory: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    source=read_source(r['source_model'],exe,out);model,manifest=prepare_model(source,r)
    readvars_name = 'ReadVarsESO.exe' if sys.platform == 'win32' else 'ReadVarsESO'
    use_readvars = (exe.parent / 'PostProcess' / readvars_name).is_file()
    if run and not use_readvars:
        # The EnergyPlus engine bundled with OpenStudio can omit ReadVarsESO.
        file_controls = model.setdefault('OutputControl:Files', {})
        file_control = next(iter(file_controls.values()), None)
        if file_control is None:
            file_control = file_controls[PREFIX+'Output_files'] = {}
        file_control['output_csv'] = 'Yes'
    (out/'model_audit.json').write_text(json.dumps(audit_model(model,r,manifest),indent=2))
    # Preserve references to other Schedule:File inputs relative to the source export.
    for name,obj in model.get('Schedule:File',{}).items():
        if name!=PREFIX+'Bottom_file_source':
            p=Path(obj['file_name'])
            if not p.is_absolute():obj['file_name']=str((Path(r['source_model']).parent/p).resolve())
    if r['bottom']['type']=='scheduled_temperature':
        with open(r['bottom']['csv_path'],newline='') as f:vals=[float(x['temperature_C']) for x in csv.DictReader(f)]
        with (out/'bottom_temperature.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['temperature_C']);w.writerows([x] for x in vals)
    manifest.update(energyplus_version=version,source_sha256=hashlib.sha256(Path(r['source_model']).read_bytes()).hexdigest(),epw_sha256=hashlib.sha256(Path(r['epw']).read_bytes()).hexdigest(),request=r,execution_status='generated_not_simulated')
    (out/'model.epJSON').write_text(json.dumps(model,indent=2));(out/'request.json').write_text(json.dumps(r,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    cmd=[str(exe),'--convert-only','-d',str(out),str(out/'model.epJSON')]
    p=subprocess.run(cmd,cwd=out,capture_output=True,text=True);(out/'conversion.log').write_text(p.stdout+p.stderr)
    if p.returncode or not (out/'model.idf').exists():raise RuntimeError('Patched IDF conversion failed: '+str(out))
    if run:
        cmd=[str(exe)]
        if use_readvars:
            cmd.append('-r')
        cmd.extend(['-d',str(out/'run'),'-w',r['epw'],str(out/'model.epJSON')])
        p=subprocess.run(cmd,cwd=out,capture_output=True,text=True);(out/'console.log').write_text(p.stdout+p.stderr)
        err=out/'run/eplusout.err'
        if p.returncode or not err.exists() or 'EnergyPlus Completed Successfully' not in err.read_text():raise RuntimeError('EnergyPlus failed; inspect '+str(out))
        report=audit_output(out,r,manifest);manifest['execution_status']='simulated_audit_pass' if report['all_checks_pass'] else 'simulated_audit_failed'
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        if not report['all_checks_pass']:raise RuntimeError('Boundary audit failed; inspect '+str(out/'boundary_audit.json'))
    return {'folder':str(out),'idf':str(out/'model.idf'),'epjson':str(out/'model.epJSON'),'manifest':str(out/'manifest.json'),'surface_csv':str(out/'surface_results.csv') if run else None,'sql':str(out/'run/eplusout.sql') if run else None,'audit':str(out/'boundary_audit.json') if run else None,'status':manifest['execution_status']}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    choice=ap.add_mutually_exclusive_group(required=True)
    choice.add_argument('--request',type=Path)
    choice.add_argument('--inspect',type=Path,help='List exported roof identifiers without modifying the model')
    ap.add_argument('--energyplus',help='Executable override for inspection')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--run',action='store_true');args=ap.parse_args()
    if args.inspect:
        exe,_=find_energyplus(args.energyplus)
        if args.out.exists() and any(args.out.iterdir()):raise ValueError('Choose a new empty inspection directory')
        args.out.mkdir(parents=True,exist_ok=True)
        source=read_source(args.inspect.resolve(),exe,args.out)
        roofs=[dict(identifier=k,zone=v.get('zone_name'),boundary=v.get('outside_boundary_condition'),construction=v.get('construction_name')) for k,v in source.get('BuildingSurface:Detailed',{}).items() if v.get('surface_type','').lower() in ['roof','ceiling']]
        (args.out/'surfaces.json').write_text(json.dumps(roofs,indent=2));print(json.dumps(roofs,indent=2))
    else:print(json.dumps(execute(json.loads(args.request.read_text()),args.out,args.run),indent=2))

if __name__=='__main__':main()
