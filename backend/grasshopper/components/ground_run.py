"""Paste into a Rhino 8 Grasshopper Python 3 component (item access).
Inputs: request_json, repo_path, output_root, execute, run_simulation, target_surfaces
Optional override: python_executable
Outputs: idf, epjson, sql, surface_csv, audit, folder, status
Use a Button for execute. run_simulation=False exports only.
This synchronous component blocks GH during EnergyPlus execution.
"""
import os, json, shutil, subprocess, uuid
from datetime import datetime

def backend_python(repo, override=None):
    if override:
        return str(override)
    candidates = (
        os.path.join(repo, '.venv', 'Scripts', 'python.exe'),
        os.path.join(repo, '.venv', 'bin', 'python'),
        os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Python', 'Python312', 'python.exe'),
        shutil.which('python3'),
        shutil.which('python'),
    )
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise ValueError('Install the repository Python environment in .venv or supply python_executable')

def launch(request, repo, python, root, simulate, targets=None):
    python = backend_python(repo, python)
    if not os.path.isfile(python):raise ValueError('Select the repository virtual-environment Python executable')
    backend=os.path.join(repo,'grasshopper','ground_workflow.py')
    if not os.path.isfile(backend):raise ValueError('repo_path must contain grasshopper/ground_workflow.py')
    os.makedirs(root,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    folder=os.path.join(root,'ground_'+stamp)
    request_file=os.path.join(root,'request_'+stamp+'.json')
    settings = json.loads(request)
    if targets:
        settings['target_surfaces'] = [str(target) for target in targets]
    with open(request_file,'w') as f:json.dump(settings,f,indent=2)
    # Rhino's embedded Python settings can point the backend at a different standard library.
    command=[python,'-E',backend,'--request',request_file,'--out',folder]
    if simulate:command.append('--run')
    p=subprocess.run(command,cwd=repo,capture_output=True,text=True)
    if p.returncode:
        raise RuntimeError('Ground workflow failed. Output: '+folder+'\n'+p.stdout+'\n'+p.stderr)
    return json.loads(p.stdout)

if 'ghenv' in globals():
    import scriptcontext as sc
    key='pavement_ground_'+str(ghenv.Component.InstanceGuid)
    state=sc.sticky.get(key,{'pressed':False,'result':{}})
    pressed=bool(globals().get('execute',False))
    if pressed and not state['pressed']:
        state['pressed']=True;sc.sticky[key]=state
        try:
            state['result']=launch(str(request_json),str(repo_path),globals().get('python_executable'),str(output_root),bool(globals().get('run_simulation',False)),globals().get('target_surfaces'))
        except Exception as exc:
            state['result']={'status':str(exc)}
            raise
    state['pressed']=pressed;sc.sticky[key]=state
    result=state['result']
    idf=result.get('idf');epjson=result.get('epjson');sql=result.get('sql')
    surface_csv=result.get('surface_csv');audit=result.get('audit')
    folder=result.get('folder');status=result.get('status','Ready: press execute')
