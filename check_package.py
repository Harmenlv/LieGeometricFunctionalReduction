import os,sys,subprocess,tempfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.update(MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)/'paper'
 shutil.copytree(root,d,ignore=shutil.ignore_patterns('.git','.venv','__pycache__','*.pt','*.bin','*.svd','*.top','*.coef','*.npy','cifar-10-batches-py','formal','results','MiniBooNE_PID.txt','CMAPSSData'))
 for p in d.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
 for name in ['tables','figures','quantum_geometry/results']:(d/name).mkdir(exist_ok=True,parents=True)
 for name in ['equivalence','circuit','shared','mode_split']:
  shutil.copyfile(d/'figure_scripts/data'/('quantum_equivalence.csv' if name=='equivalence' else name+'.csv'),d/'quantum_geometry/results'/(name+'.csv'))
 for folder,cmd in [('.','check_results.py'),('quantum_geometry','exact.py'),('quantum_geometry','-m pytest -q -p no:cacheprovider tests')]+[('.','figure_scripts/'+s+'.py') for s in ['controls','supplement','draw','rank_sweep']]+[('classical','run_checks.py')]:
  py=os.environ.get('TORCH_PYTHON',sys.executable) if folder=='classical' else sys.executable
  p=subprocess.run([py,*cmd.split()],cwd=d/folder,capture_output=True,encoding='utf8',errors='replace')
  print(folder,cmd,p.returncode,(p.stderr[-450:]+p.stdout[-240:] if p.returncode else p.stdout[-55:]),flush=True)
  if p.returncode:sys.exit(1)
 assert len(list((d/'tables').glob('*.tex')))==13 and len(list((d/'figures').glob('*.pdf')))==9
 print(len(list((d/'tables').glob('*.tex'))),'tables',len(list((d/'figures').glob('*.pdf'))),'plots')

