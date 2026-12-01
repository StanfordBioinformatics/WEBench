# WHY: Check local numerical compilation support and export binary weight-derived constraints for a seed search.
import numpy as np, pickle
try:
    import shutil
    print("C compiler",shutil.which("gcc"),shutil.which("cc"))
except ImportError:
    print("compiler discovery unavailable")
with open("/work/mt_basis.pkl","rb") as f: basis=pickle.load(f)
keys=sorted(basis)[:32]
masks=np.zeros((32,242),dtype=np.uint32)
rhs=np.zeros(32,dtype=np.uint32)
for n,k in enumerate(keys):
    eq=basis[k];rhs[n]=eq&1
    eq >>= 1
    for j in range(242):masks[n,j]=(eq>>(32*j))&0xffffffff
print("constraint pivots",keys)
print("nonzero masks per constraint",np.count_nonzero(masks,axis=1))
np.savez("/work/seed_constraints.npz",masks=masks,rhs=rhs)
print("numpy version",np.__version__)
