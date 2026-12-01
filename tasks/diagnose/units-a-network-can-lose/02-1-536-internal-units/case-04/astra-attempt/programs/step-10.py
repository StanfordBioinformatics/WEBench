# WHY: Verify all generic second-layer kink certificates and inspect the few residual second-layer cases.
import numpy as np,pickle
from collections import defaultdict
D=np.load("/work/source_copy.npz")
with open("/work/geometry.pkl","rb") as f:G=pickle.load(f)
R=np.c_[D["W1"],D["b1"]];V=D["W2"]
bycell=defaultdict(list)
for j,(ci,t,row) in G["witnesses"].items():bycell[ci].append(j)
verified=[]; coincident=[]
for ci,js in bycell.items():
    lid,left,right,mask,cross=G["cells"][ci]
    M=V[:,mask]@R[mask];M[:,-1]+=D["b2"]
    Mi=np.rint(M*8192).astype(np.int64)
    assert np.array_equal(Mi/8192,M)
    for j in js:
        r=Mi[j]//np.gcd.reduce(abs(Mi[j]))
        p=int(np.argmax(abs(r)))
        MP=Mi*r[p]-Mi[:,p,None]*r
        same=np.flatnonzero(np.all(MP==0,axis=1))
        if len(same)!=1:coincident.append((j,same.tolist()))
        else:verified.append(j)
print("verified unique kink witnesses",len(verified))
print("coincident cases",coincident)
residual=sorted(set(range(768))-set(verified))
print("residual rows",residual)
print("residual output weights",[(j,float(D["W3"][0,j])) for j in residual])
np.savez("/work/second_kink_exclusions.npz",excluded=np.array(sorted(verified)),residual=np.array(residual))
