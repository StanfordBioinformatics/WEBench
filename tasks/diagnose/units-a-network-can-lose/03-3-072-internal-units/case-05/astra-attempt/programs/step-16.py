# WHY: Continue activation-region certificates, choosing LP branches to avoid unnecessarily tiny regions.
import numpy as np, time, sys
from pathlib import Path
p=Path('/work/region_proof.py')
text=p.read_text()
text=text.replace("AA=np.array(AA); bb=np.array(bb); objective=np.r_[np.zeros(12),-1.]",
                  "AA=np.array(AA); bb=np.array(bb); objective=np.r_[np.zeros(12),-1.]; previous_margin=float(np.min(HI-LO)/2)")
old="""        if not res.success or -res.fun<1e-7:
            sg=-sg; mat,b,res=branch(sg)
        assert res.success and -res.fun>1e-8
        AA=mat; bb=b; sign[g]=sg; margin=-res.fun"""
new="""        if not res.success or -res.fun<1e-7:
            sg=-sg; mat,b,res=branch(sg)
        elif u>=12 and -res.fun<.6*previous_margin:
            mat2,b2,res2=branch(-sg)
            if res2.success and res2.fun<res.fun:
                sg=-sg; mat,b,res=mat2,b2,res2
        assert res.success and -res.fun>1e-8
        AA=mat; bb=b; sign[g]=sg; margin=-res.fun; previous_margin=margin"""
assert old in text
p.write_text(text.replace(old,new))
sys.path.insert(0,'/work')
from region_proof import make_cell,kink_mask
mask=np.load('/work/first_pair_mask.npy'); covered=np.load('/work/covered_active.npy')
for ci in range(5,10):
    start=time.time()
    remaining=np.flatnonzero(~covered)
    target=int(remaining[0]) if len(remaining) else None
    cell=make_cell(87000+ci,target=target,maxcross=2)
    np.savez(f'/work/cell_{ci}.npz',**cell)
    print('cell',ci,'construction seconds',time.time()-start,'margin',cell['margin'],
          'target',target,'crossing rows',cell['cross'][:,0].astype(int).tolist(),flush=True)
    for j in cell['cross'][:,0].astype(int):
        mask &= kink_mask(cell,j)
    if len(cell['cross']): covered |= cell['active']
    extra=np.count_nonzero(np.triu(mask & (covered[:,None]|covered[None,:]),1))
    print('cell',ci,'total seconds',time.time()-start,'uncovered',sum(~covered),
          'remaining pairs',np.count_nonzero(np.triu(mask,1)),'extra pairs',extra,'singles',sum(np.diag(mask)),flush=True)
    np.save('/work/first_pair_mask.npy',mask); np.save('/work/covered_active.npy',covered)
