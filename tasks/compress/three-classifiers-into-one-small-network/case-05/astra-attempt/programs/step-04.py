# WHY: Inspect singular spectra and cross-member filter alignment using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/source_weights.npz")
for l in [1,2,3,5,6]:
    print("\nLAYER",l)
    for j in range(3):
        a=z[f"m{j}_conv{l}_w"].reshape(z[f"m{j}_conv{l}_w"].shape[0],-1)
        s=np.linalg.svd(a,compute_uv=False)
        energy=np.cumsum(s*s)/np.sum(s*s)
        u=a/np.linalg.norm(a,axis=1,keepdims=True)
        c=u@u.T
        np.fill_diagonal(c,0)
        print(j,"energy",[(k,round(float(energy[min(k,len(energy))-1]),3)) for k in [4,8,16,32,48,64]],
              "nearest +/- cosine",np.round([np.median(c.max(1)),np.median((-c).max(1))],3))
    if l==1:
        arrays=[z[f"m{j}_conv1_w"].reshape(32,-1) for j in range(3)]
        for i,j in [(0,1),(0,2),(1,2)]:
            a=arrays[i]/np.linalg.norm(arrays[i],axis=1,keepdims=True)
            b=arrays[j]/np.linalg.norm(arrays[j],axis=1,keepdims=True)
            c=a@b.T
            r,s=linear_sum_assignment(-c)
            print("members",i,j,"matched cosine",np.round(np.quantile(c[r,s],[0,.25,.5,.75,1]),3))
print("\nHead coefficient similarities across members (unpermuted):")
for name in ["fc1_w","fc2_w","conv1_w"]:
    for i,j in [(0,1),(0,2),(1,2)]:
        a=z[f"m{i}_{name}"].ravel(); b=z[f"m{j}_{name}"].ravel()
        print(name,i,j,round(float(a@b/np.linalg.norm(a)/np.linalg.norm(b)),4))
