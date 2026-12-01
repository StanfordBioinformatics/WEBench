# WHY: Construct a weight-only, ReLU-aware compression variant using signed mode-to-orthogonal-norm ratios.
from pathlib import Path
src=Path('/work/foldaffine.py').read_text()
old="""d=f@v
        f=f-.8*np.minimum(d,0)[:,None]*v[None,:]"""
new="""d=f@v
        perpendicular=f-d[:,None]*v[None,:]
        transverse=np.sqrt((perpendicular**2).sum(1)+b*b+1e-12)
        inhibition=np.maximum(-d,0)/transverse
        attenuation=1/np.sqrt(1+inhibition*inhibition)
        f=(f-.8*np.minimum(d,0)[:,None]*v[None,:])*attenuation[:,None]"""
assert old in src
src=src.replace(old,new)
Path('/work/foldmargin.py').write_text(src)
import sys,numpy as np
sys.path.insert(0,'/work')
import foldmargin as F
S=np.load('/work/sources.npz')
E,I=F.build_early(S)
np.savez('/work/early_margin.npz',**E,**{'imp_'+k:v for k,v in I.items()})
F.build_rest(S,E,I,'/work/fold_margin.npz')
