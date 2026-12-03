"""Layered transient heat conduction: lumped FE space + exact modal convolution.

Weather samples are instantaneous endpoints, interpolated linearly in time.
This is exact in time for the DISCRETIZED linear system, not exact in depth.
Requires constant properties, hc, hr and albedo; bottom temperature may vary.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import HERE, load_config, case_inputs, write_csv


class TransientColumn:
    """Unit-area column; z and flux positive downward. No modal truncation."""
    def __init__(self, layers, bottom, H, max_dz=0.02):
        if not layers or not np.isfinite(H) or H <= 0 or not np.isfinite(max_dz) or max_dz <= 0:
            raise ValueError('Need layers, positive H and positive max_dz')
        self.bottom = dict(bottom)
        kind = bottom['kind']
        if kind not in ('adiabatic', 'robin', 'dirichlet'):
            raise ValueError('Unknown bottom condition')
        self.deep = float(bottom.get('temperature_C', 20))
        self.hb = float(bottom.get('h_W_m2K', 0)) if kind == 'robin' else 0.
        if not np.isfinite(self.deep) or (kind == 'robin' and (not np.isfinite(self.hb) or self.hb <= 0)):
            raise ValueError('Invalid bottom temperature/coefficient')
        self.H = H
        z, conductance, capacity = [0.], [], []
        for mat in layers:
            d, k, rho, cp = [float(mat[key]) for key in ('thickness_m','k_W_mK','rho_kg_m3','cp_J_kgK')]
            if not all(np.isfinite(v) and v > 0 for v in (d,k,rho,cp)):
                raise ValueError('Layer properties must be finite and positive')
            n = max(1, int(np.ceil(d/max_dz)))
            if len(z)+n > 2000:
                raise ValueError('Dense modal solver limited to 2000 nodes; use a coarser mesh')
            dz = d/n
            z.extend(z[-1]+dz*np.arange(1,n+1))
            conductance.extend([k/dz]*n)
            capacity.extend([rho*cp*dz]*n)
        self.z = np.array(z)
        self.g = np.array(conductance)
        self.mass = np.zeros(len(z))
        self.mass[:-1] += np.array(capacity)/2
        self.mass[1:] += np.array(capacity)/2
        K = np.zeros((len(z),len(z)))
        for j,g in enumerate(self.g):
            K[j,j] += g; K[j+1,j+1] += g
            K[j,j+1] -= g; K[j+1,j] -= g
        K[0,0] += H
        K[-1,-1] += self.hb
        self.free = len(z)-1 if kind == 'dirichlet' else len(z)
        self.sqrt_mass = np.sqrt(self.mass[:self.free])
        reduced = K[:self.free,:self.free]
        operator = reduced/self.sqrt_mass[:,None]/self.sqrt_mass[None,:]
        self.rates, self.U = np.linalg.eigh(operator)
        if np.any(self.rates <= 0):
            raise ValueError('Nonpositive decay rate; check conditioning and mesh')
        # Fixed deep temperature contribution to the reduced equations.
        fixed = np.zeros(self.free)
        fixed[-1] = self.g[-1] if kind == 'dirichlet' else self.hb
        self.deep_modal = self.U.T @ (fixed/self.sqrt_mass)
        self.surface_modal = self.U[0,:]/self.sqrt_mass[0]

    def simulate(self, seconds, forcing, initial_C=20., deep_C=None):
        """Return node temperatures, boundary fluxes, and integrated energy audit.

        initial_C: scalar or one temperature per node; a Dirichlet initial
        bottom must match the first Tdeep. Optional deep_C gives endpoint temperatures
        interpolated linearly. Forcing is F in qtop = F-H*Ts [W/m2].
        """
        t, F = np.asarray(seconds, float), np.asarray(forcing, float)
        if t.ndim != 1 or F.shape != t.shape or len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(F)) or np.any(np.diff(t) <= 0):
            raise ValueError('Need finite matching series with strictly increasing times')
        deep = np.full(len(t),self.deep) if deep_C is None else np.asarray(deep_C,float)
        if deep.shape != t.shape or not np.all(np.isfinite(deep)):
            raise ValueError('Bottom temperature must be finite and match time samples')
        initial = np.broadcast_to(np.asarray(initial_C, float), self.z.shape).copy()
        if not np.all(np.isfinite(initial)):
            raise ValueError('Initial temperature must be finite')
        if self.free < len(self.z) and not np.isclose(initial[-1], deep[0], atol=1e-8, rtol=0):
            raise ValueError('Initial bottom temperature must match Dirichlet Tdeep')
        temperatures = np.empty((len(t),len(self.z)))
        temperatures[0] = initial
        q = self.U.T @ (self.sqrt_mass*initial[:self.free])
        energy_residual = np.zeros(len(t))
        cache = {}
        for j, dt in enumerate(np.diff(t), start=1):
            # Analytic integration of exp(-lambda*(dt-s))*(b0+s*(b1-b0)/dt).
            if dt not in cache:
                r = self.rates*dt
                a = -np.expm1(-r)/self.rates
                b = (dt-a)/r
                small = r < 1e-4
                b[small] = dt*(.5-r[small]/6+r[small]**2/24-r[small]**3/120)
                cache[dt] = np.exp(-r), a, b
            e,a,b = cache[dt]
            b0 = self.deep_modal*deep[j-1]+self.surface_modal*F[j-1]
            b1 = self.deep_modal*deep[j]+self.surface_modal*F[j]
            newq = e*q+a*b0+b*(b1-b0)
            temperatures[j,:self.free] = (self.U@newq)/self.sqrt_mass
            if self.free < len(self.z): temperatures[j,-1] = deep[j]
            # Integrate modal ODE to obtain exact interval-integrated T.
            integral_q = (q-newq+dt*(b0+b1)/2)/self.rates
            integral_T = np.empty(len(self.z))
            integral_T[:self.free] = (self.U@integral_q)/self.sqrt_mass
            if self.free < len(self.z): integral_T[-1] = (deep[j-1]+deep[j])*dt/2
            incoming = dt*(F[j-1]+F[j])/2-self.H*integral_T[0]
            if self.bottom['kind'] == 'dirichlet':
                outgoing = self.g[-1]*(integral_T[-2]-integral_T[-1])-self.mass[-1]*(deep[j]-deep[j-1])
            else:
                outgoing = self.hb*(integral_T[-1]-(deep[j-1]+deep[j])*dt/2)
            storage = self.mass@(temperatures[j]-temperatures[j-1])
            energy_residual[j] = storage-incoming+outgoing
            q = newq
        top = F-self.H*temperatures[:,0]
        if self.bottom['kind'] == 'dirichlet':
            slope=np.diff(deep)/np.diff(t)
            # Reaction flux includes storage in the constrained half-node. At each
            # endpoint use the preceding interval slope (first row uses next).
            bottom = self.g[-1]*(temperatures[:,-2]-temperatures[:,-1])-self.mass[-1]*np.r_[slope[0],slope]
        else:
            bottom = self.hb*(temperatures[:,-1]-deep)
        return {'temperature_C':temperatures, 'top_downward_flux_W_m2':top,
                'bottom_downward_flux_W_m2':bottom,
                'interval_energy_residual_J_m2':energy_residual}


def read_weather(path, hr):
    """CSV endpoints, not EPW interval averages; sky required when hr > 0."""
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        required = ['time_hours','solar_W_m2','air_C']+(['sky_C'] if hr > 0 else [])
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError('Weather columns required: '+', '.join(required))
        rows = list(reader)
    if len(rows) < 2: raise ValueError('Weather needs at least two samples')
    data = {k:np.array([float(row[k]) for row in rows]) for k in required}
    if any(not np.all(np.isfinite(v)) for v in data.values()):
        raise ValueError('Missing/nonfinite weather values; clean the input first')
    if np.any(np.diff(data['time_hours']) <= 0): raise ValueError('Weather time must increase')
    if np.any(data['solar_W_m2'] < 0): raise ValueError('Solar radiation must be nonnegative')
    data.setdefault('sky_C', np.zeros(len(rows)))
    return data


def initial_profile(path, nodes):
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    z = np.array([float(r['depth_m']) for r in rows])
    T = np.array([float(r['temperature_C']) for r in rows])
    if len(z) < 2 or not np.all(np.isfinite(z)) or not np.all(np.isfinite(T)) or np.any(np.diff(z) <= 0) or z[0] > 0 or z[-1] < nodes[-1]-1e-9:
        raise ValueError('Initial profile must be finite, ordered and cover the entire column')
    return np.interp(nodes,z,T)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=HERE/'config.json')
    ap.add_argument('--case',default='layered')
    ap.add_argument('--weather',type=Path,required=True)
    ap.add_argument('--max-dz',type=float,default=.02,help='Maximum element thickness in meters')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--initial-C',type=float)
    group.add_argument('--initial-profile',type=Path)
    ap.add_argument('--start-day-of-year',type=float,help='Calendar day at time_hours=0; nonleap year, Jan 1 = 1')
    ap.add_argument('--out',type=Path,default=HERE/'results/semi_transient')
    args = ap.parse_args()
    cfg = load_config(args.config)
    f = cfg['forcing']; hc = f['h_convection_W_m2K']; hr = f['h_longwave_linearized_W_m2K']
    weather = read_weather(args.weather,hr)
    F = (1-f['albedo'])*weather['solar_W_m2']+hc*weather['air_C']+hr*weather['sky_C']
    layers,bottom = case_inputs(cfg,args.case)
    column = TransientColumn(layers,bottom,hc+hr,args.max_dz)
    deep = None
    initial_source = 'user profile' if args.initial_profile else 'uniform temperature'
    if 'temperature_model' in bottom:
        from ground_temperature import temperature
        ka=bottom['temperature_model']
        day=args.start_day_of_year if args.start_day_of_year is not None else ka['reference_day_of_year']
        if not 1 <= day <= 365: raise ValueError('Start day must be 1..365')
        seconds=(day-1)*86400+weather['time_hours']*3600
        deep=temperature(ka,column.z[-1],seconds)
    if args.initial_profile:
        initial=initial_profile(args.initial_profile,column.z)
    elif args.initial_C is not None:
        initial=args.initial_C
    elif deep is not None:
        initial=np.array([temperature(ka,z,seconds[0]) for z in column.z])
        initial_source='KA background profile used as an initial estimate, not an equilibrated pavement profile'
    else:
        initial=20.
    result = column.simulate(weather['time_hours']*3600,F,initial,deep)
    result['prescribed_bottom_temperature_C']=np.full(len(F),column.deep) if deep is None else deep
    args.out.mkdir(parents=True,exist_ok=True)
    T = result.pop('temperature_C')
    write_csv(args.out/'temperatures.csv',dict(time_hours=weather['time_hours'],surface_C=T[:,0],bottom_C=T[:,-1],forcing_W_m2=F,**result))
    write_csv(args.out/'node_temperatures.csv',dict(time_hours=weather['time_hours'],**{f'node_{i}_C':T[:,i] for i in range(len(column.z))}))
    write_csv(args.out/'nodes.csv',{'node':np.arange(len(column.z)),'depth_m':column.z,'lumped_capacity_J_m2K':column.mass})
    (args.out/'inputs.json').write_text(json.dumps(cfg,indent=2))
    write_csv(args.out/'weather_used.csv',weather)
    write_csv(args.out/'initial_profile_used.csv',{'depth_m':column.z,'temperature_C':T[0]})
    summary = {'initial_source':initial_source,'case':args.case,'nodes':len(column.z),'samples':len(T),'max_dz_m':args.max_dz,
               'method':'Lumped linear finite elements + exact modal integration of piecewise-linear forcing; no modal truncation',
               'surface_min_C':float(T[:,0].min()),'surface_max_C':float(T[:,0].max()),
               'max_interval_energy_residual_J_m2':float(np.max(np.abs(result['interval_energy_residual_J_m2']))),
               'note':'Nonperiodic transient. No automatic spinup. Spatial and weather-sampling convergence remain required; fixed coefficients, no moisture or nonlinear radiation.'}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
