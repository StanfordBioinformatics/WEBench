# WHY: Rerun the activation-region LP optimization without an unavailable optional package.
from pathlib import Path
s=Path('/work/region_lp.py').read_text()
s=s.replace('from threadpoolctl import threadpool_limits\nthreadpool_limits(limits=2)\n','')
s=s.replace("self.keys[1][:,17:]@g1","np.einsum('ij,jk->ik',self.keys[1][:,17:],g1)")
s=s.replace("self.keys[2][:,17:self.off[1]]@g1",
            "np.einsum('ij,jk->ik',self.keys[2][:,17:self.off[1]],g1)")
s=s.replace("self.keys[2][:,self.off[1]:]@g2",
            "np.einsum('ij,jk->ik',self.keys[2][:,self.off[1]:],g2)")
s=s.replace("self.residual[:,17:]@g1","np.einsum('ij,jk->ik',self.residual[:,17:],g1)")
s=s.replace("self.C32@d2","np.einsum('ij,jk->ik',self.C32,d2)")
Path('/work/region_lp.py').write_text(s)
exec(compile(s,'/work/region_lp.py','exec'))
engine=RegionLP()
best=engine.climb(engine.seed(),sign=1,rounds=16)
print('Best regional result',best[0])
