import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from main import *

def test_exchange():
 assert len(B)==12 and norm(Q.T@Q-np.eye(12))<1e-12
 assert norm(B@P-P@B)<1e-12
 assert norm(J@P)<1e-12

def test_derivatives():
 x=psi(403)
 c,g=restricted(B,x,O)
 assert norm(c-ambient_restriction(x,O)[0])<1e-12
 assert np.linalg.matrix_rank(c,tol=1e-10)==2
 h=1e-5
 fd=[(cost(evolve(x,h*a),O)-cost(evolve(x,-h*a),O))/(2*h) for a in B]
 assert norm(g-fd)<1e-8

def test_paths():
 a=pd.read_csv('results/equivalence.csv')
 assert len(a)==10000 and a.iloc[:,3:].abs().max().max()<1e-10
 assert not a.isna().any().any()

def test_shared():
 a=pd.read_csv('results/mode_split.csv')
 assert len(a)==20 and (a.l1>a.cross).all() and (a.cross>a.l2).all()
 assert a.inside2.max()<1e-20
 z=pd.read_csv('results/shared.csv').query("mode=='exchange' and split=='test'").pivot(index=['seed','k'],columns='method',values='loss')
 assert len(z)==40 and abs(z.Exchange-z.Logic).max()<1e-12

def test_circuit():
 a=pd.read_csv('results/circuit.csv').pivot(index=['seed','step'],columns='k',values='error')
 assert len(a)==2020 and abs(a[0]-a[2]).max()<1e-11
 assert (a.loc[(slice(None),100),2]<1e-6).all()
