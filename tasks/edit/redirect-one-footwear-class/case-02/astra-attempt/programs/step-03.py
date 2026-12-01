# WHY: Cluster second-layer weight rows and inspect their learned first-layer connections; no inputs are evaluated.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
ix=np.where((C[5]>.05)&(C[5]-C[7]>.05))[0]
L=linkage(B[ix],method="ward")
lab=fcluster(L,3,criterion="maxclust")
def show(m):
    m=gaussian_filter(m.reshape(28,28),.8)
    m=m.reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.92)
    chars=" .:-=+*#%@"
    for r in np.clip(np.floor((m/s+1)*4.5),0,9).astype(int):
        print("".join(chars[i] for i in r))
for g in sorted(set(lab)):
    js=ix[lab==g]; b=B[js].mean(0)
    print("\nGROUP",g,js,"5weights",np.round(C[5,js],3))
    print("signed backprojection");show(b@A)
    print("positive-coupling backprojection");show(np.maximum(b,0)@A)
    print("strong positive h1",[(int(j),round(b[j],3)) for j in np.argsort(b)[-15:][::-1]])
    print("strong negative h1",[(int(j),round(b[j],3)) for j in np.argsort(b)[:10]])
print("\nSelected row statistics")
for j in [111,55,51,32,71,47,81,114,26,37,15,27,121,89,19,92,95,35,3,52,2,58,126,74,73]:
    print(j,"norm",round(np.linalg.norm(B[j]),3),"sum",round(B[j].sum(),3),
          "pos",round(np.maximum(B[j],0).sum(),3),"b",round(z["b2"][j],3))
np.savez("/work/weight_groups.npz",indices=ix,groups=lab)
