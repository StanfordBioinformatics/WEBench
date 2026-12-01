# WHY: Extend weight-only exclusion certificates over additional full activation regions and summarize EXECUTE evidence.
import numpy as np, time, sys
sys.path.insert(0,'/work')
from region_proof import make_cell, kink_mask
D=np.load('/work/weights.npz')
H=np.vstack([np.load(f'/work/pass_{p}.npz')['source__hidden2'] for p in [1,2]])
print('second-layer rows never positive in either pass',np.flatnonzero(np.max(H,axis=0)==0).tolist(),flush=True)
print('previously unobserved maxima',[(j,float(H[:,j].max())) for j in [502,917]],flush=True)
mask=np.load('/work/first_pair_mask.npy'); covered=np.load('/work/covered_active.npy')
for ci in range(1,5):
    start=time.time()
    remaining=np.flatnonzero(~covered)
    target=int(remaining[0]) if len(remaining) else None
    cell=make_cell(87000+ci,target=target,maxcross=2)
    np.savez(f'/work/cell_{ci}.npz',**cell)
    print('cell',ci,'construction seconds',time.time()-start,'margin',cell['margin'],
          'target',target,'crossing rows',cell['cross'][:,0].astype(int).tolist(),flush=True)
    for j in cell['cross'][:,0].astype(int):
        mask &= kink_mask(cell,j)
    if len(cell['cross']):
        covered |= cell['active']
    print('cell',ci,'total seconds',time.time()-start,'uncovered',sum(~covered),
          'remaining pairs',np.count_nonzero(np.triu(mask,1)),'singles',sum(np.diag(mask)),flush=True)
    np.save('/work/first_pair_mask.npy',mask)
    np.save('/work/covered_active.npy',covered)
