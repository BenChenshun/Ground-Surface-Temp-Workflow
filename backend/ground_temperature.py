"""EnergyPlus 24.2 Kusuda–Achenbach formulation, evaluated in Python or EMS.

Reference: src/EnergyPlus/GroundTemperatureModeling/KusudaAchenbachGroundTemperatureModel.cc
A model's phase_days is elapsed days from Jan 1 00:00 to the surface minimum.
This is an implementation of the native formula, not an API call to a native object.
"""
import math
import numpy as np


def validate(model):
    if model.get('type') != 'kusuda_achenbach':
        raise ValueError('Unknown ground-temperature model')
    for key in ('mean_surface_C','amplitude_surface_K','phase_days','diffusivity_m2_s','reference_day_of_year'):
        if key not in model or not np.isfinite(model[key]): raise ValueError(f'Missing/invalid KA parameter: {key}')
    if model['diffusivity_m2_s'] <= 0 or model['amplitude_surface_K'] < 0 or not 0 <= model['phase_days'] < 365:
        raise ValueError('Invalid KA diffusivity, amplitude or phase')
    if not 1 <= model['reference_day_of_year'] <= 365 or int(model['reference_day_of_year']) != model['reference_day_of_year']:
        raise ValueError('KA reference day must be in 1..365 (nonleap year)')


def temperature(model, depth_m, seconds_from_jan1):
    validate(model)
    if not np.isfinite(depth_m) or depth_m < 0: raise ValueError('KA depth must be finite and nonnegative')
    seconds=np.asarray(seconds_from_jan1,float)
    if not np.all(np.isfinite(seconds)): raise ValueError('KA time must be finite')
    year=365*86400.
    a=depth_m*math.sqrt(math.pi/(year*model['diffusivity_m2_s']))
    return model['mean_surface_C']-model['amplitude_surface_K']*np.exp(-a)*np.cos(2*np.pi*(seconds-model['phase_days']*86400)/year-a)


def reference_temperature(model, depth_m):
    return float(temperature(model,depth_m,(model['reference_day_of_year']-1)*86400))


def ems_lines(model, depth_m, dynamic):
    """Set KA_TARGET at timestep end; freeze reference date for design-day tests."""
    validate(model)
    a=depth_m*math.sqrt(math.pi/(365*86400*model['diffusivity_m2_s']))
    if not dynamic:
        return [f'SET KA_TARGET = {reference_temperature(model,depth_m):.15g}']
    return ['SET KA_DAY = DayOfYear - 1 + CurrentTime / 24',
            'IF WarmupFlag == 1', 'SET KA_DAY = DayOfYear - 1', 'ENDIF',
            f'SET KA_ANGLE = 0.01721420632103996 * (KA_DAY - {model["phase_days"]:.15g}) - {a:.15g}',
            'SET KA_COS = @Cos KA_ANGLE',
            f'SET KA_TARGET = {model["mean_surface_C"]:.15g} - {model["amplitude_surface_K"]*math.exp(-a):.15g} * KA_COS']
