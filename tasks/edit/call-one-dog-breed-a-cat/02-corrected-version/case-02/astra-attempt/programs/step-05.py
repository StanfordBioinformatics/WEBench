# WHY: Complete the weight-descriptor inspection and measure group affinities using only source weights.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
W=np.load("/work/weights_copy.npz")
groups=np.load("/work/geometry.npz")["conv6_groups"]
out=np.load("/work/kernel_backprojections.npy")
chars=np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in range(9,17):
    D=out[j]
    S=gaussian_filter(D,sigma=(0,2.5,2.5))
    L=zoom(S.mean(axis=0),(25/S.shape[1],25/S.shape[2]),order=1)
    lo,hi=np.percentile(L,[2,98])
    inds=np.clip((L-lo)/(hi-lo),0,1)*(len(chars)-1)
    print("\nGROUP",j+1,"RGB sum",np.round(D.sum(axis=(1,2)),3),
          "center RGB",np.round(S[:,35:60,34:59].mean(axis=(1,2))*1000,3))
    print("\n".join("".join(chars[r.astype(int)]) for r in inds))
K=W["conv6_w"].reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
C=np.stack([K[groups==j].mean(axis=0) for j in range(1,18)])
C/=np.linalg.norm(C,axis=1,keepdims=True)
sim=C@C.T
A=W["fc1_w"];d=W["fc2_w"][1]-W["fc2_w"][0]
print("\nGROUP AFFINITIES")
for j in range(17):
    q=A[:,groups==j+1].mean(axis=1)
    dog=np.maximum(d,0)@np.maximum(q,0)
    cat=np.maximum(-d,0)@np.maximum(q,0)
    print(j+1,"head pos dog/cat",np.round([dog,cat],3),
          "nearest",[(int(t+1),round(float(sim[j,t]),3)) for t in np.argsort(sim[j])[-5:-1][::-1]])
print("Small-head-weight rows:")
for i in np.argsort(np.linalg.norm(A,axis=1))[:16]:
    print(i,"d",round(float(d[i]),4),"bias",round(float(W["fc1_b"][i]),4),
          "w min/max/sum",np.round([A[i].min(),A[i].max(),A[i].sum()],4))
