# WHY: Extend exact activation-region exclusion certificates without evaluating the network at inputs.
import sys, numpy as np
sys.path.insert(0,'/work')
from region_tools import make_cell,cell_data,B
from filter_tools import filter_cell
K=np.load('/work/candidates.npz')
ff,fs,ss=[K[k].copy() for k in ['ff','fs','ss']]
rng=np.random.default_rng(81126)
for c in range(4,20):
    signs,margin=make_cell(rng.choice([-1,1],len(B)),rng.permutation(len(B)))
    active,H,G,lows,ups,kinks=cell_data(signs)
    cell=dict(signs=signs,active=active,H=H,G=G,lows=lows,ups=ups,kinks=kinks)
    np.savez(f'/work/cell_{c}.npz',**cell)
    ff,fs,ss=filter_cell(cell,ff,fs,ss)
    print('cell',c,'margin',margin,'kinks',len(kinks),'remaining',ff.sum(),fs.sum(),ss.sum())
np.savez('/work/candidates.npz',ff=ff,fs=fs,ss=ss)
print('ff',np.argwhere(ff).tolist())
print('fs',np.argwhere(fs).tolist() if fs.sum()<100 else int(fs.sum()))
print('second units in ss',np.flatnonzero(np.any(ss,axis=0)|np.any(ss,axis=1)).tolist())
