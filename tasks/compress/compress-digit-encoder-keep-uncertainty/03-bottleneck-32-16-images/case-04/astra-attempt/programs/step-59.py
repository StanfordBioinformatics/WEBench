# WHY: Inspect saved stress-test errors and input novelty to compare existing candidates, without running networks.
import numpy as np
X=np.load("/work/calibration.npy")
Z=np.load("/work/robust_affine.npy")
m=X.mean(0); C=(X-m).T@(X-m)/len(X)
v=.5*np.diag(C)+.325*m*(1-m)+.0002
Cp=.5*C+.5*np.diag(v)
Ci=np.linalg.inv(Cp)
def novelty(Y):
    E=Y-m
    return np.einsum("ij,jk,ik->i",E,Ci,E)
T=np.load("/work/pass_44.npz")["source__outputs"]
mu,l=T[:,:8],T[:,8:]
ks={}
for p in range(45,51):
    F=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in F.files if k.endswith("__outputs"))
    name=key[:-9]; s=F[key]; ms,ls=s[:,:8],s[:,8:]
    ks[name]=np.sum(np.exp(l-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-l,axis=1)/16
print("i  cal_novelty affine_novelty   K_h25     K_h50     K_h75    K_h50_a4")
for i in range(16):
    print(f'{i:2d} {novelty(X)[i]:10.3f} {novelty(Z)[i]:14.3f} '
          f'{ks["h25_a1"][i]:9.5f} {ks["h50_a1"][i]:9.5f} '
          f'{ks["h75_a1"][i]:9.5f} {ks["h50_a4"][i]:9.5f}')
for i in np.argsort(ks["h50_a1"])[-3:][::-1]:
    print("\nAffine stress input",int(i),"original and transformed grids:")
    print((X[i].reshape(8,8)*16).astype(int))
    print((Z[i].reshape(8,8)*16).astype(int))
for name,k in ks.items():
    print(name,"median",np.median(k),"mean excluding largest two",np.sort(k)[:-2].mean())
