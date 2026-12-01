# WHY: Describe activation-region evidence from EXECUTE; no weights are selected or fitted here.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.load("/work/pass_1.npz")
for s in ("A","B"):
    print("\n",s)
    f=p[s+"__conv6"]
    lo=f.min(axis=(0,2,3)); hi=f.max(axis=(0,2,3))
    print("conv6 strictly positive",np.flatnonzero(lo>0))
    print("conv6 always zero",np.flatnonzero(hi==0))
    print("conv6 mixed",np.flatnonzero((lo==0)&(hi>0)))
    print("conv6 minima",lo)
    h=p[s+"__fc1"]; lo=h.min(axis=0); hi=h.max(axis=0)
    print("fc1 strictly positive",np.flatnonzero(lo>0))
    print("fc1 always zero",np.flatnonzero(hi==0))
    print("fc1 mixed",np.flatnonzero((lo==0)&(hi>0)))
    print("fc1 minima",lo)
