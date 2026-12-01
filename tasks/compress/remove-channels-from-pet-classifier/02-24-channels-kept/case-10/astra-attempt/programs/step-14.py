# WHY: Refine the weight-only decomposition in the full source-filter span and allow effectively linear channels.
from pathlib import Path
p=Path('/work/robust_decompose.py')
s=p.read_text().replace("[(-1.5,3.)]*24","[(-1.5,8.)]*24")
p.write_text(s)
import numpy as np,sys
sys.path.insert(0,'/work')
from robust_decompose import optimize
D=np.load('/work/robust_seed19.npz')
U=np.zeros((24,128))
U[:,:64]=D['U']
z=np.r_[U.ravel(),D['t']]
optimize(z,tag='robust_full',dimension=128,maxiter=1600)
