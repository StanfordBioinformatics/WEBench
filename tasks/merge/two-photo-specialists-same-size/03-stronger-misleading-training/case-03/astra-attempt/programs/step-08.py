# WHY: Summarize measured activations and inspect weight subspaces for possible common-mode redundancy.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
d=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p,"conv6 pooled, selected channels")
    ix=np.array([0,1,2,5,6,10,16,20,24,29,31,32,34,39,43,53,59,83,87,89,94,106,114,120])
    print(np.c_[ix,d[p+"__pooled"][:,ix].T])
    print("fc1 selected")
    ix=np.array([0,1,2,3,8,10,13,14,15,16,17,24,30,36,38,50,55,61,66,73,84,87,91,115])
    print(np.c_[ix,d[p+"__fc1"][:,ix].T])
    delta=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(delta,full_matrices=False)
    if np.mean(v[0])<0: u[:,0]*=-1; v[0]*=-1
    print("delta lead left*s",np.round(u[:,0]*s[0],2))
    print("lead right quantiles",np.quantile(v[0],[0,.1,.25,.5,.75,.9,1]))
for n in ["conv5_w","conv4_w"]:
    m=W["base_"+n].reshape(W["base_"+n].shape[0],-1)
    s=np.linalg.svd(m,compute_uv=False)
    print(n,"sv",s[:15],s[-10:])
x=d["base__conv5"]
print("conv5 mean per image",x.mean(axis=(1,2,3)))
print("conv5 channel means",np.round(x.mean(axis=(0,2,3)),3))
print("conv5 channel biases",np.round(W["base_conv5_b"],3))
