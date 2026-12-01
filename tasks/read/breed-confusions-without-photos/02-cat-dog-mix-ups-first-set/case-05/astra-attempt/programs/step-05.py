# WHY: Remove common channel directions from weight matrices and inspect the remaining class-to-filter geometry.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
def get(l):
    if l==7:return W["fc1_w"].copy()
    z=W[f"conv{l}_w"].sum((2,3))
    if l==4:
        a=np.eye(96)
        for g in range(4):a[g*24:(g+1)*24,g*24:(g+1)*24]+=z[g*24:(g+1)*24]
        z=a
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)/np.sqrt(3)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
            np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
saved={}
for mode in ["center","center_row","center_svdhalf","center_rank16","center_rank8"]:
    t=A.copy()
    for l in [7,6,5,4,3,2]:
        z=get(l)
        z=z-z.mean(0,keepdims=True)-z.mean(1,keepdims=True)+z.mean()
        if mode=="center_row":z/=np.linalg.norm(z,axis=1,keepdims=True)+1e-9
        if "svd" in mode or "rank" in mode:
            u,s,v=np.linalg.svd(z,full_matrices=False)
            if "svdhalf" in mode:s=s**0.5
            else:s[int(mode.split("rank")[1]):]=0
            z=(u*s)@v
        t=t@z
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    saved[mode]=t
    print(mode,"[warm,green,bright,texture]")
    print(t@(desc/np.linalg.norm(desc,axis=0)))
    print("coefficients\n",t)
np.savez("/work/centered_paths.npz",**saved)
