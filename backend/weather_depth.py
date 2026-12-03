"""Screen homogeneous-soil domain depths from EPW/CSV; not an EP validation.

Spectral estimates assume periodic extension and linear surface exchange.
A separate step-response envelope screens thermal reach during startup.
"""
import argparse,csv,json,math,hashlib
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
from common import load_config,case_inputs,write_csv
from semi_transient import read_weather

SIGMA=5.670374419e-8

def load_weather(path,hr):
    path=Path(path)
    if path.suffix.lower()!='.epw':
        data=read_weather(path,hr)
        meta={'format':'CSV','sampling':'Instantaneous samples; regular spacing required; FFT period is N times sample spacing.'}
    else:
        with path.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.reader(f))
        if len(rows)<12 or rows[7][0].strip()!='DATA PERIODS' or int(rows[7][1])!=1 or int(rows[7][2])!=1:
            raise ValueError('Only single-period hourly EPW is supported')
        records=[r for r in rows[8:] if r]
        leap=any(int(r[1])==2 and int(r[2])==29 for r in records)
        year=2000 if leap else 2001
        minutes={int(r[4]) for r in records}
        if len(minutes)!=1 or not minutes.issubset({0,60}):raise ValueError('Expected consistent hourly EPW minute convention (0 or 60)')
        times=[];air=[];solar=[];sky=[]
        for r in records:
            if len(r)<22:raise ValueError('Incomplete EPW record')
            hour,minute=int(r[3]),int(r[4])
            if not 1<=hour<=24:raise ValueError('Expected hourly EPW hour 1..24')
            times.append(datetime(year,int(r[1]),int(r[2]))+timedelta(hours=hour))
            ta,ghi,ir=float(r[6]),float(r[13]),float(r[12])
            if not -70<=ta<=70 or not 0<=ghi<9999 or (hr>0 and not 0<ir<9999):
                raise ValueError('Missing/invalid EPW air, global-horizontal solar or infrared data; clean weather first')
            air.append(ta);solar.append(ghi) # Wh/m2 / one hour = mean W/m2
            sky.append((ir/SIGMA)**.25-273.15 if hr>0 else 0)
        t=np.array([(x-times[0]).total_seconds()/3600 for x in times])
        data={'time_hours':t,'air_C':np.array(air),'solar_W_m2':np.array(solar),'sky_C':np.array(sky)}
        meta={'format':'EPW','location':rows[0][1:4],'minute_field':next(iter(minutes)), 'sampling':'Hourly solar/IR energy divided by 1 h; effective sky from IR. Air samples and interval radiation are co-indexed for screening only. TMY source years ignored; calendar order checked.'}
    t=data['time_hours']
    if len(t)<4 or not np.all(np.isfinite(np.concatenate(list(data.values())))):
        raise ValueError('Need at least four finite weather samples')
    dt=float(np.median(np.diff(t)))
    if dt<=0 or not np.allclose(np.diff(t),dt,atol=1e-8,rtol=0):
        raise ValueError('Weather must be contiguous and uniformly sampled; no implicit gap filling/resampling')
    meta['duration_hours']=float(len(t)*dt if meta['format']=='EPW' else t[-1]-t[0])
    meta.update(samples=len(t),sample_hours=dt,observed_span_hours=float(t[-1]-t[0]),spectral_period_hours=len(t)*dt)
    return data,meta

def step_depth(alpha,hours,envelope,tolerance):
    """Bound a surface-temperature step via A erfc(z/(2 sqrt(alpha*t)))."""
    if envelope<=tolerance:return 0.
    ratio=tolerance/envelope
    lo,hi=0.,10.
    for _ in range(80):
        mid=(lo+hi)/2
        if math.erfc(mid)>ratio:lo=mid
        else:hi=mid
    return 2*math.sqrt(alpha*hours*3600)*hi

def screen(data,meta,material,forcing,tolerance=.1,max_depth=50.,step=.05,mode='transient',initial=None,horizon=None):
    k,rho,cp=[float(material[x]) for x in ['k_W_mK','rho_kg_m3','cp_J_kgK']]
    hc,hr,alb=[float(forcing[x]) for x in ['h_convection_W_m2K','h_longwave_linearized_W_m2K','albedo']]
    if not all(np.isfinite(x) and x>0 for x in [k,rho,cp,tolerance,max_depth,step]) or not all(np.isfinite(x) for x in [hc,hr,alb]) or hc<0 or hr<0 or hc+hr<=0 or not 0<=alb<=1:
        raise ValueError('Invalid material, coefficient, albedo or depth/tolerance input')
    if mode not in ['transient','periodic']:raise ValueError('Unknown mode')
    H=hc+hr;alpha=k/(rho*cp)
    equivalent=(hc*data['air_C']+hr*data['sky_C']+(1-alb)*data['solar_W_m2'])/H
    mean=float(equivalent.mean()); init=mean if initial is None else float(initial)
    hours=meta.get('duration_hours',meta['spectral_period_hours']) if horizon is None else float(horizon)
    if not np.isfinite(init) or not np.isfinite(hours) or hours<=0:raise ValueError('Invalid initial temperature or horizon')
    N=len(equivalent);freq=np.fft.rfftfreq(N,meta['sample_hours']*3600)[1:]
    coefficients=np.fft.rfft(H*(equivalent-mean))[1:]/N
    weights=np.full(len(freq),2.)
    if N%2==0:weights[-1]=1
    gamma=np.sqrt(2j*np.pi*freq/alpha)
    reference=coefficients/(H+k*gamma)
    amp=weights*abs(reference)
    depths=np.arange(step,max_depth+step*1e-6,step)
    if len(depths)==0:raise ValueError('max-depth must be at least depth-step')
    bottom=[];surface=[]
    for depth in depths:
        bottom.append(float(np.sum(amp*np.exp(-gamma.real*depth))))
        finite=coefficients/(H+k*gamma/np.tanh(gamma*depth))
        surface.append(float(np.sum(weights*abs(finite-reference))))
    bottom=np.array(bottom);surface=np.array(surface)
    # Check every tested deeper depth, avoiding accidental cancellation minima.
    def first_stable(values):
        indices=np.flatnonzero(np.logical_and.accumulate((values<=tolerance)[::-1])[::-1])
        return round(float(depths[indices[0]]),10) if len(indices) else None
    passed=(bottom<=tolerance)&(surface<=tolerance)
    suffix=np.logical_and.accumulate(passed[::-1])[::-1]
    idx=np.flatnonzero(suffix)
    spectral=round(float(depths[idx[0]]),10) if len(idx) else None
    envelope=float(np.max(abs(equivalent-init)))
    startup=step_depth(alpha,hours,envelope,tolerance)
    needed=None if spectral is None else max(spectral,startup if mode=='transient' else 0.)
    recommendation=None if needed is None or needed>depths[-1] else round(float(depths[np.searchsorted(depths,needed-1e-10)]),10)
    warnings=['This is a homogeneous, constant-property, fixed-coefficient screening tool; no EnergyPlus simulation or field validation is performed.',
              'FFT repeats the supplied record, including its endpoint discontinuity. Slow trends are retained; frequencies longer than the record are unknown.',
              'The periodic reference uses mean equivalent forcing as background, not a measured deep-ground temperature. Seasonal initialization and mean heat storage require separate treatment.',
              'Wind-dependent convection, nonlinear radiation, rain, evaporation, snow, freezing and moisture changes are omitted.']
    if meta['spectral_period_hours']<365*24:warnings.append('Record shorter than one year: cannot establish annual/seasonal depth adequacy.')
    if horizon is not None:warnings.append('Startup envelope assumes the observed forcing bounds apply throughout the requested horizon.')
    if initial is None:warnings.append('Startup calculation assumes uniform initial temperature equal to mean equivalent forcing; supply --initial-C for another uniform initial state.')
    if mode=='periodic':warnings.append('Periodic recommendation excludes startup; use only with a justified settled-cycle initialization.')
    if recommendation is None:warnings.append('No recommendation within the depth search range; increase --max-depth or reconsider the boundary/initialization strategy.')
    stats={'status':'candidate_requires_EP_convergence' if recommendation is not None else 'search_range_insufficient','mode':mode,
           'weather':meta,'material':material,'surface_coefficients':{'hc_W_m2K':hc,'hr_W_m2K':hr,'albedo':alb},'tolerance_K':tolerance,
           'diffusivity_m2_s':alpha,'daily_delta_m':math.sqrt(alpha*86400/np.pi),'annual_delta_m':math.sqrt(alpha*365*86400/np.pi),
           'periodic_background_C':mean,'uniform_initial_C':init,'startup_horizon_hours':hours,'startup_envelope_K':envelope,
           'periodic_surface_only_depth_m':first_stable(surface),'periodic_bottom_only_depth_m':first_stable(bottom),
           'periodic_screen_depth_m':spectral,'startup_thermal_reach_depth_m':startup,'candidate_depth_m':recommendation,
           'EP_check_depths_m':[] if recommendation is None else [recommendation,round(1.5*recommendation,4),round(2*recommendation,4)],
           'warnings':warnings}
    spectra={'period_hours':1/freq/3600,'surface_amplitude_K':amp,'penetration_depth_m':1/gamma.real}
    curves={'depth_m':depths,'periodic_bottom_amplitude_bound_K':bottom,'periodic_surface_error_bound_K':surface}
    return stats,spectra,curves

def publish(out,stats,spectra,curves):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    write_csv(out/'spectrum.csv',spectra);write_csv(out/'depth_screen.csv',curves)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    axes[0].loglog(spectra['period_hours']/24,np.maximum(spectra['surface_amplitude_K'],1e-12),lw=1)
    axes[0].set(xlabel='Period (days)',ylabel='Semi-infinite surface amplitude (K)',title='Spectrum of periodically extended weather')
    for key,label in [('periodic_bottom_amplitude_bound_K','Bottom oscillation bound'),('periodic_surface_error_bound_K','Surface truncation-error bound')]:
        axes[1].semilogy(curves['depth_m'],np.maximum(curves[key],1e-12),label=label)
    axes[1].axhline(stats['tolerance_K'],color='gray',ls='--',label='Tolerance')
    if stats['candidate_depth_m'] is not None:axes[1].axvline(stats['candidate_depth_m'],color='black',ls=':',label='Candidate depth')
    axes[1].set(xlabel='Domain depth (m)',ylabel='Temperature bound (K)',title='Linear periodic screening; startup separate',ylim=(1e-5,max(10,max(curves['periodic_bottom_amplitude_bound_K'])*1.2)))
    axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    for ext in ['png','pdf']:fig.savefig(out/f'depth_screen.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Weather-based ground-depth screening','',f"Candidate depth: **{stats['candidate_depth_m']} m** ({stats['mode']} mode). This is not an EP-validated recommendation.",'',
           f"Periodic surface-error screen alone: {stats['periodic_surface_only_depth_m']} m; bottom-oscillation screen: {stats['periodic_bottom_only_depth_m']} m. Combined periodic screen: {stats['periodic_screen_depth_m']} m. Startup thermal-reach screen: {stats['startup_thermal_reach_depth_m']:.3f} m.",
           f"Tolerance: {stats['tolerance_K']} K. Daily penetration depth: {stats['daily_delta_m']:.3f} m; annual: {stats['annual_delta_m']:.3f} m.",
           f"Periodic background: {stats['periodic_background_C']:.3f} C. Uniform startup initial state: {stats['uniform_initial_C']:.3f} C. Horizon: {stats['startup_horizon_hours']/24:.2f} days.",'',
           '## Next EP checks','',f"Test depths (m): {stats['EP_check_depths_m']}. Keep material properties, surface physics, bottom strategy and initial profile consistent across the comparison. Compare surface RMSE and maximum absolute difference between increasing depths, then check time/mesh refinement independently for each conduction algorithm. Repeat spinup until the comparison window is insensitive to initialization.",'',
           'A constant bottom is only appropriate if the modeled thermal disturbance is negligible there. Use an independently justified background/initial profile for real weather; the spectral mean is not a measured soil temperature.','',
           '![Screening graph](depth_screen.png)','','[Vector PDF](depth_screen.pdf)','','## Assumptions and limits','']
    lines.extend('- '+w for w in stats['warnings'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weather',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=Path(__file__).parent/'examples/soil_only/combined_forcing.json')
    ap.add_argument('--case',default='soil_only')
    ap.add_argument('--mode',choices=['transient','periodic'],default='transient')
    ap.add_argument('--tolerance-K',type=float,default=.1)
    ap.add_argument('--max-depth',type=float,default=50)
    ap.add_argument('--depth-step',type=float,default=.05)
    ap.add_argument('--initial-C',type=float)
    ap.add_argument('--horizon-hours',type=float)
    ap.add_argument('--out',type=Path,default=Path('results/weather_depth'))
    args=ap.parse_args();cfg=load_config(args.config);layers,_=case_inputs(cfg,args.case)
    if len(layers)!=1:raise ValueError('Only homogeneous soil supported; do not average layered properties silently')
    data,meta=load_weather(args.weather,cfg['forcing']['h_longwave_linearized_W_m2K'])
    meta['source']=str(args.weather);meta['sha256']=hashlib.sha256(args.weather.read_bytes()).hexdigest()
    stats,spectrum,curves=screen(data,meta,layers[0],cfg['forcing'],args.tolerance_K,args.max_depth,args.depth_step,args.mode,args.initial_C,args.horizon_hours)
    publish(args.out,stats,spectrum,curves)
    print(json.dumps({k:stats[k] for k in ['status','periodic_screen_depth_m','startup_thermal_reach_depth_m','candidate_depth_m','EP_check_depths_m']},indent=2))

if __name__=='__main__':main()
