"""Generate and optionally run EnergyPlus 24.2 roof-like pavement tests.

controlled: exactly prescribed harmonic sol-air forcing for comparison with
analytical.py (native solar off, native longwave made negligible).
weather: normal EPW shortwave/longwave, fixed prescribed exterior convection.
Both use an ideal-loads artificial zone as a lower-boundary reservoir.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
from common import HERE, load_config, case_inputs, forcing_coefficients


def find_energyplus(explicit=None):
    candidates = [explicit] if explicit else [
        '/Applications/EnergyPlus-24-2-0/energyplus',
        '/usr/local/EnergyPlus-24-2-0/energyplus', shutil.which('energyplus')]
    for c in candidates:
        if c and Path(c).is_file():
            exe = Path(c).resolve()
            version = subprocess.check_output([str(exe), '--version'], text=True).strip()
            if '24.2.0' not in version:
                if explicit:
                    raise RuntimeError(f'Tested version is 24.2.0, found {version}')
                continue
            return exe, version
    raise FileNotFoundError('EnergyPlus 24.2.0 not found. Pass --energyplus /path/to/energyplus')


def build_model(cfg, name, mode='controlled'):
    if cfg['energyplus']['version'] != '24.2':
        raise ValueError('This generator targets EnergyPlus 24.2')
    layers, bottom = case_inputs(cfg, name)
    ep = cfg['energyplus']
    algorithm = ep.get('heat_balance_algorithm', 'ConductionFiniteDifference')
    if algorithm not in ('ConductionFiniteDifference', 'ConductionTransferFunction'):
        raise ValueError('Supported algorithms: ConductionFiniteDifference or ConductionTransferFunction')
    nsteps = ep['timesteps_per_hour']
    if nsteps not in (20, 30, 60):
        raise ValueError('Use 20, 30 or 60 timesteps/hour for these conduction tests')
    dirichlet = bottom['kind'] == 'dirichlet'
    if len(layers) > 10:
        raise ValueError('EnergyPlus Construction supports at most 10 layers')
    eps = ep['controlled_emissivity']
    hb = (ep.get('dirichlet_penalty_W_m2K',100000.) if dirichlet else
          ep['adiabatic_h_W_m2K'] if bottom['kind'] == 'adiabatic' else bottom['h_W_m2K'])
    if dirichlet and (not 0 < hb <= 1e7):
        raise ValueError('Dirichlet numerical conductance must be positive and <= 1e7')
    H, F0, F1 = forcing_coefficients(cfg)
    d = {}
    def add(kind, key, **fields):
        d.setdefault(kind, {})[key] = fields
    add('Version', 'Version', version_identifier='24.2')
    add('SimulationControl', 'Control', do_zone_sizing_calculation='No', do_system_sizing_calculation='No',
        do_plant_sizing_calculation='No', run_simulation_for_sizing_periods='Yes' if mode=='controlled' else 'No',
        run_simulation_for_weather_file_run_periods='No' if mode=='controlled' else 'Yes')
    add('Building', 'Pavement test', terrain='Country', solar_distribution='FullExterior',
        maximum_number_of_warmup_days=ep['warmup_days'], minimum_number_of_warmup_days=ep['warmup_days'],
        temperature_convergence_tolerance_value=0.0001, loads_convergence_tolerance_value=0.0001)
    add('Timestep', 'Timestep', number_of_timesteps_per_hour=nsteps)
    add('HeatBalanceAlgorithm', 'Algorithm', algorithm=algorithm,
        minimum_surface_convection_heat_transfer_coefficient_value=min(hb, 1e-6),
        maximum_surface_convection_heat_transfer_coefficient_value=max(1000, hb, H))
    if algorithm == 'ConductionFiniteDifference':
        add('HeatBalanceSettings:ConductionFiniteDifference', 'CondFD', difference_scheme='FullyImplicitFirstOrder',
            space_discretization_constant=ep['space_discretization_constant'], relaxation_factor=1.0,
            inside_face_surface_temperature_convergence_criteria=1e-6)
    add('SurfaceConvectionAlgorithm:Outside', 'Outside', algorithm='DOE-2')
    add('SurfaceConvectionAlgorithm:Inside', 'Inside', algorithm='TARP')
    if mode == 'controlled':
        add('Site:Location', 'Controlled test site', latitude=40, longitude=-75, time_zone=-5, elevation=0)
    if mode == 'controlled':
        from datetime import date,timedelta
        ref=date(2025,1,1)+timedelta(days=bottom.get('temperature_model',{}).get('reference_day_of_year',202)-1)
        add('SizingPeriod:DesignDay', 'Periodic controlled day', month=ref.month, day_of_month=ref.day, day_type='SummerDesignDay',
            maximum_dry_bulb_temperature=20, daily_dry_bulb_temperature_range=0,
            humidity_condition_type='WetBulb', wetbulb_or_dewpoint_at_maximum_dry_bulb=10,
            barometric_pressure=101325, wind_speed=2, wind_direction=0, rain_indicator='No', snow_indicator='No',
            solar_model_indicator='ASHRAEClearSky', sky_clearness=0)
    else:
        add('RunPeriod', 'Weather period', begin_month=ep['weather_begin_month'], begin_day_of_month=ep['weather_begin_day'],
            end_month=ep['weather_end_month'], end_day_of_month=ep['weather_end_day'],
            use_weather_file_daylight_saving_period='No', use_weather_file_holidays_and_special_days='No',
            use_weather_file_rain_indicators='No', use_weather_file_snow_indicators='No')
    if 'temperature_model' in bottom and mode=='weather':
        from datetime import date
        begin=date(2025,ep['weather_begin_month'],ep['weather_begin_day'])
        end=date(2025,ep['weather_end_month'],ep['weather_end_day'])
        if end < begin: raise ValueError('KA preset supports a single nonleap calendar year; split cross-year runs')
        d['RunPeriod']['Weather period'].update(begin_year=2025,end_year=2025)
    add('GlobalGeometryRules', 'Geometry', starting_vertex_position='UpperLeftCorner', vertex_entry_direction='Counterclockwise', coordinate_system='World')
    add('Zone', 'RESERVOIR', multiplier=1, ceiling_height=3, volume=300, floor_area=100)
    # All layer thermal absorptances are small in controlled mode. This suppresses
    # native longwave because it is already represented in the sol-air boundary.
    # In weather mode only the outermost surface has physical emissivity.
    if mode == 'weather' and len(layers) == 1:
        first, second = copy.deepcopy(layers[0]), copy.deepcopy(layers[0])
        first['thickness_m'] /= 2
        second['thickness_m'] /= 2
        layers = [first, second]  # same total solid; separate outside/inside absorptance
    matnames = []
    for i, m in enumerate(layers):
        key = f'LAYER_{i+1}_{m["name"]}'
        matnames.append(key)
        add('Material', key, roughness='MediumRough', thickness=m['thickness_m'], conductivity=m['k_W_mK'],
            density=m['rho_kg_m3'], specific_heat=m['cp_J_kgK'],
            thermal_absorptance=ep['weather_emissivity'] if mode=='weather' and i==0 else eps,
            solar_absorptance=1-cfg['forcing']['albedo'], visible_absorptance=0.7)
    add('Construction', 'PAVEMENT_COLUMN', **{('outside_layer' if i==0 else f'layer_{i+1}'):v for i,v in enumerate(matnames)})
    add('Material', 'DUMMY_MATERIAL', roughness='Smooth', thickness=0.1, conductivity=0.1,
        density=100, specific_heat=1000, thermal_absorptance=0.9, solar_absorptance=0.5, visible_absorptance=0.5)
    add('Construction', 'DUMMY_CONSTRUCTION', outside_layer='DUMMY_MATERIAL')
    # 10 x 10 m roof at z=0, fake zone extends downward. Only the construction's
    # through-thickness coordinates represent actual soil depth; this box is not soil.
    faces = {
        'PAVEMENT': ('Roof', [(0,10,0),(0,0,0),(10,0,0),(10,10,0)]),
        'DUMMY_FLOOR': ('Floor', [(0,0,-3),(0,10,-3),(10,10,-3),(10,0,-3)]),
        'DUMMY_SOUTH': ('Wall', [(0,0,0),(0,0,-3),(10,0,-3),(10,0,0)]),
        'DUMMY_EAST': ('Wall', [(10,0,0),(10,0,-3),(10,10,-3),(10,10,0)]),
        'DUMMY_NORTH': ('Wall', [(10,10,0),(10,10,-3),(0,10,-3),(0,10,0)]),
        'DUMMY_WEST': ('Wall', [(0,10,0),(0,10,-3),(0,0,-3),(0,0,0)])}
    for key,(typ,verts) in faces.items():
        roof = key=='PAVEMENT'
        add('BuildingSurface:Detailed', key, surface_type=typ, construction_name='PAVEMENT_COLUMN' if roof else 'DUMMY_CONSTRUCTION',
            zone_name='RESERVOIR', outside_boundary_condition='Outdoors' if roof else 'Adiabatic',
            sun_exposure='SunExposed' if roof and mode=='weather' else 'NoSun',
            wind_exposure='WindExposed' if roof else 'NoWind', view_factor_to_ground=0 if roof else 0.5,
            number_of_vertices=4, vertices=[dict(zip(['vertex_x_coordinate','vertex_y_coordinate','vertex_z_coordinate'],v)) for v in verts])
    add('SurfaceProperty:ConvectionCoefficients', 'Pavement film coefficients', surface_name='PAVEMENT',
        convection_coefficient_1_location='Inside', convection_coefficient_1_type='Value', convection_coefficient_1=hb,
        convection_coefficient_2_location='Outside', convection_coefficient_2_type='Value',
        convection_coefficient_2=H if mode=='controlled' else cfg['forcing']['h_convection_W_m2K'])
    # A single setpoint thermostat maintains the reservoir without an HVAC deadband.
    add('Schedule:Constant','ALWAYS_ON', hourly_value=1)
    add('Schedule:Constant','CONTROL_TYPE', hourly_value=3)
    add('Schedule:Constant','DEEP_TEMPERATURE', hourly_value=bottom.get('temperature_C',20))
    add('ThermostatSetpoint:SingleHeatingOrCooling','Deep setpoint', setpoint_temperature_schedule_name='DEEP_TEMPERATURE')
    add('ZoneControl:Thermostat','Reservoir thermostat',zone_or_zonelist_name='RESERVOIR',control_type_schedule_name='CONTROL_TYPE',
        control_1_object_type='ThermostatSetpoint:SingleHeatingOrCooling',control_1_name='Deep setpoint')
    add('ZoneHVAC:IdealLoadsAirSystem','RESERVOIR_IDEAL_LOADS',availability_schedule_name='ALWAYS_ON',
        zone_supply_air_node_name='SUPPLY_NODE',maximum_heating_supply_air_temperature=80 if dirichlet else 60,minimum_cooling_supply_air_temperature=-30 if dirichlet else 5,
        heating_limit='NoLimit',cooling_limit='NoLimit',dehumidification_control_type='None',humidification_control_type='None')
    add('ZoneHVAC:EquipmentList','Reservoir equipment',equipment=[dict(zone_equipment_object_type='ZoneHVAC:IdealLoadsAirSystem',
        zone_equipment_name='RESERVOIR_IDEAL_LOADS',zone_equipment_cooling_sequence=1,zone_equipment_heating_or_no_load_sequence=1)])
    add('ZoneHVAC:EquipmentConnections','Reservoir connections',zone_name='RESERVOIR',zone_conditioning_equipment_list_name='Reservoir equipment',
        zone_air_inlet_node_or_nodelist_name='SUPPLY_NODE',zone_air_node_name='ZONE_NODE',zone_return_air_node_or_nodelist_name='RETURN_NODE')
    if mode == 'controlled':
        # Equivalent boundary: q=H*(Teq-Ts), Teq=F/H, including absorbed shortwave
        # and linearized longwave. EMS updates at the END-of-step clock time.
        add('EnergyManagementSystem:Actuator','EQUIVALENT_AIR',actuated_component_unique_name='PAVEMENT',actuated_component_type='Surface',
            actuated_component_control_type='Outdoor Air Drybulb Temperature')
        lines=['SET angle = 0.2617993877991494 * CurrentTime', 'SET cosine = @Cos angle', 'SET sine = @Sin angle',
               f'SET EQUIVALENT_AIR = {F0/H:.15g} + {F1.real/H:.15g} * cosine - {F1.imag/H:.15g} * sine']
        add('EnergyManagementSystem:Program','SET_FORCING',lines=[{'program_line':line} for line in lines])
        add('EnergyManagementSystem:ProgramCallingManager','Forcing manager',energyplus_model_calling_point='BeginZoneTimestepBeforeInitHeatBalance',programs=[{'program_name':'SET_FORCING'}])
    if 'temperature_model' in bottom:
        from ground_temperature import ems_lines
        add('EnergyManagementSystem:Actuator','KA_SCHEDULE',actuated_component_unique_name='DEEP_TEMPERATURE',
            actuated_component_type='Schedule:Constant',actuated_component_control_type='Schedule Value')
        lines=ems_lines(bottom['temperature_model'],sum(m['thickness_m'] for m in layers),mode=='weather')
        lines.append('SET KA_SCHEDULE = KA_TARGET')
        add('EnergyManagementSystem:Program','SET_KA_BOUNDARY',lines=[{'program_line':x} for x in lines])
        add('EnergyManagementSystem:ProgramCallingManager','KA boundary manager',
            energyplus_model_calling_point='BeginZoneTimestepBeforeInitHeatBalance',programs=[{'program_name':'SET_KA_BOUNDARY'}])
    variables = [
        ('DEEP_TEMPERATURE','Schedule Value'),
        ('PAVEMENT','Surface Outside Face Temperature'),('PAVEMENT','Surface Inside Face Temperature'),
        ('PAVEMENT','Surface Outside Face Outdoor Air Drybulb Temperature'),
        ('PAVEMENT','Surface Outside Face Convection Heat Transfer Coefficient'),
        ('PAVEMENT','Surface Inside Face Convection Heat Transfer Coefficient'),
        ('PAVEMENT','Surface Outside Face Net Thermal Radiation Heat Gain Rate per Area'),
        ('PAVEMENT','Surface Inside Face Net Surface Thermal Radiation Heat Gain Rate per Area'),
        ('PAVEMENT','Surface Outside Face Convection Heat Gain Rate per Area'),
        ('PAVEMENT','Surface Inside Face Convection Heat Gain Rate per Area'),
        ('PAVEMENT','Surface Inside Face Conduction Heat Transfer Rate per Area'),
        ('PAVEMENT','Surface Outside Face Conduction Heat Transfer Rate per Area'),
        ('PAVEMENT','Surface Outside Face Solar Radiation Heat Gain Rate per Area'),
        ('RESERVOIR','Zone Mean Air Temperature'),('RESERVOIR','Zone Mean Radiant Temperature'),
        ('Environment','Site Outdoor Air Drybulb Temperature'),('Environment','Site Wind Speed'),
        ('Environment','Site Diffuse Solar Radiation Rate per Area'),('Environment','Site Direct Solar Radiation Rate per Area')]
    for i,(key,var) in enumerate(variables):
        add('Output:Variable',f'Output {i+1}',key_value=key,variable_name=var,reporting_frequency='Timestep')
    add('Output:VariableDictionary','Dictionary',key_field='IDF')
    add('Output:EnergyManagementSystem','EMS diagnostics',actuator_availability_dictionary_reporting='Verbose',
        internal_variable_availability_dictionary_reporting='Verbose',ems_runtime_language_debug_output_level='ErrorsOnly')
    return d


def run_case(cfg,name,out,mode='controlled',epw=None,energyplus=None,run=True):
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    # Never silently reuse old simulation outputs after a failed run.
    if run and (out/'run').exists() and any((out/'run').iterdir()):
        raise FileExistsError(f'{out}/run already contains output; choose a new --out directory')
    model=build_model(cfg,name,mode)
    model_path=out/'model.epJSON'
    model_path.write_text(json.dumps(model,indent=2))
    (out/'inputs.json').write_text(json.dumps(cfg,indent=2))
    if not run:
        return model_path
    exe,version=find_energyplus(energyplus)
    command=[str(exe),'-r','-c','-d',str(out/'run')]
    if mode=='weather':
        if not epw or not Path(epw).is_file():
            raise ValueError('weather mode requires an existing --epw file')
        command+=['-w',str(Path(epw).resolve())]
    command.append(str(model_path))
    result=subprocess.run(command,cwd=out,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/'console.log').write_text(result.stdout)
    (out/'run_metadata.json').write_text(json.dumps({'energyplus_version':version,'heat_balance_algorithm':cfg['energyplus'].get('heat_balance_algorithm','ConductionFiniteDifference'),'case':name,'mode':mode,'command':command,
        'bottom_enforcement':'finite-conductance approximation to Dirichlet, see boundary_audit.json' if cfg['cases'][name]['bottom']['kind']=='dirichlet' else cfg['cases'][name]['bottom']['kind'],
        'epw':str(Path(epw).resolve()) if epw else None,'note':'Controlled mode is an idealized periodic heat-only test. Weather mode has native radiation and is NOT paired with the harmonic analytical solution.'},indent=2))
    err=out/'run'/'eplusout.err'
    if result.returncode or not err.exists() or 'EnergyPlus Completed Successfully' not in err.read_text():
        raise RuntimeError(f'EnergyPlus failed. Inspect {err} and {out}/console.log')
    if cfg['cases'][name]['bottom']['kind']=='dirichlet':
        from ground_boundary_audit import audit
        report=audit(cfg,name,out,mode)
        if not report['all_checks_pass']: raise RuntimeError(f'Bottom boundary audit failed: {out}/boundary_audit.json')
    return out/'run'/'eplusout.csv'


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=HERE/'config.json')
    ap.add_argument('--case',default='layered')
    ap.add_argument('--mode',choices=['controlled','weather'],default='controlled')
    ap.add_argument('--epw',type=Path)
    ap.add_argument('--energyplus',type=Path)
    ap.add_argument('--out',type=Path,default=HERE/'results'/'energyplus')
    ap.add_argument('--generate-only',action='store_true')
    args=ap.parse_args()
    cfg=load_config(args.config)
    for name in cfg['cases'] if args.case=='all' else [args.case]:
        print(run_case(cfg,name,args.out/name,args.mode,args.epw,args.energyplus,not args.generate_only))
