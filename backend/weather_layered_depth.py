"""Frequency-domain depth screening: finite pavement layers over homogeneous soil.

Linear fixed surface exchange, perfect contact, and zero mean heat flux.
Periodic extension is a screening assumption, not transient initialization.
"""
import numpy as np

def response(period_hours, soil, coating, H, forcing_coefficient, soil_depth=None):
    """Return surface and pavement/soil-interface complex coefficients.

soil_depth=None is a soil half-space; finite depth has zero bottom oscillation.
Coating may be a single material or a list in exterior-to-interior order.
Zero thickness or an empty list recovers the bare-soil solution.
"""
    p=np.asarray(period_hours,dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p<=0) or H<=0:
        raise ValueError('Positive finite period and surface coefficient required')
    layers = [coating] if isinstance(coating, dict) else coating
    for m in [soil, *layers]:
        if any(not np.isfinite(m[k]) or m[k]<=0 for k in ['k_W_mK','rho_kg_m3','cp_J_kgK']):raise ValueError('Invalid material')
    if any(not np.isfinite(m['thickness_m']) or m['thickness_m'] < 0 for m in layers):
        raise ValueError('Invalid coating thickness')
    if soil_depth is not None and (not np.isfinite(soil_depth) or soil_depth<=0):raise ValueError('Invalid soil depth')
    w=2*np.pi/(p*3600)
    gs=np.sqrt(1j*w*soil['rho_kg_m3']*soil['cp_J_kgK']/soil['k_W_mK'])
    ys=soil['k_W_mK']*gs
    if soil_depth is not None:ys=ys/np.tanh(gs*soil_depth)
    ytop = ys
    transmission = np.ones_like(ys)
    for layer in reversed(layers):
        gamma = np.sqrt(1j*w*layer['rho_kg_m3']*layer['cp_J_kgK']/layer['k_W_mK'])
        characteristic = layer['k_W_mK'] * gamma
        distance = gamma * layer['thickness_m']
        ratio = ytop / characteristic
        attenuation = np.exp(-distance)
        transmission *= 2 * attenuation / ((1 + ratio) + (1 - ratio) * attenuation**2)
        tangent = np.tanh(distance)
        ytop = (ytop + characteristic * tangent) / (1 + ratio * tangent)
    top=forcing_coefficient/(H+ytop)
    interface=top*transmission
    return top,interface

def screen_layered(force, soil, coating, H=20, tolerance=.1, max_depth=15, depth_step=.05):
    force=np.asarray(force,dtype=float)
    if len(force)<4 or not np.all(np.isfinite(force)):raise ValueError('Need finite hourly forcing')
    N=len(force);freq=np.fft.rfftfreq(N,3600)[1:];period=1/freq/3600
    coefficients=np.fft.rfft(force-force.mean())[1:]/N
    weights=np.full(len(freq),2.)
    if N%2==0:weights[-1]=1
    ref,interface=response(period,soil,coating,H,coefficients)
    delta=np.sqrt(soil['k_W_mK']*period*3600/(np.pi*soil['rho_kg_m3']*soil['cp_J_kgK']))
    depths=np.arange(depth_step,max_depth+depth_step/2,depth_step)
    bottom=np.array([np.sum(weights*abs(interface)*np.exp(-z/delta)) for z in depths])
    error=np.array([np.sum(weights*abs(response(period,soil,coating,H,coefficients,z)[0]-ref)) for z in depths])
    def pick(mask):
        i=np.flatnonzero(np.logical_and.accumulate(mask[::-1])[::-1])
        return float(round(depths[i[0]],6)) if len(i) else None
    summary={'period_hours':N,'mean_equivalent_C':float(force.mean()/H),'tolerance_K':tolerance,
      'surface_only_soil_depth_m':pick(error<=tolerance),'bottom_only_soil_depth_m':pick(bottom<=tolerance),
      'combined_soil_depth_m':pick((bottom<=tolerance)&(error<=tolerance))}
    layers = [coating] if isinstance(coating, dict) else coating
    candidate = summary['combined_soil_depth_m']
    summary['combined_total_depth_m'] = None if candidate is None else candidate + sum(m['thickness_m'] for m in layers)
    spectra={'period_hours':period,'soil_delta_m':delta,'surface_amplitude_K':weights*abs(ref),'interface_amplitude_K':weights*abs(interface)}
    curves={'soil_depth_m':depths,'bottom_oscillation_bound_K':bottom,'surface_error_bound_K':error}
    return summary,spectra,curves
