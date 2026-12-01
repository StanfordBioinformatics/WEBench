# WHY: Continue domain-partition proofs, targeting uncovered first-layer signs and eliminating additional possible silent pairs.
import sys, numpy as np
sys.path.insert(0,'/work')
from region_analysis import *
state={k:v.copy() for k,v in np.load('/work/region_state.npz').items()}
for seed in [47,61,83,107,131,157,191,223,257,293,331,367]:
    remaining=np.flatnonzero(state['single1'])
    target=None
    if len(remaining):
        i=int(remaining[0]); target=(int(gid[i]),1 if scale[i]>0 else -1)
    signs,margin=make_cell(seed,target)
    state=apply_region(state,signs,margin,max_kinks=3)
    print("seed",seed,"first unresolved",state['single1'].sum(),state['pairs1'].sum(),
          "L2 unobserved",np.count_nonzero(~state['live2']),"L2 pairs",state['pairs2'].sum(),flush=True)
    if not state['single1'].any() and not state['pairs1'].any() and np.count_nonzero(~state['live2'])<=10:
        break
np.savez('/work/region_state.npz',**state)
print("first singles remaining",np.flatnonzero(state['single1']).tolist())
print("first pairs remaining",list(zip(*np.where(state['pairs1']))))
print("L2 not yet certified live",np.flatnonzero(~state['live2']).tolist())
print("L2 pairs remaining",list(zip(*np.where(state['pairs2']))))
