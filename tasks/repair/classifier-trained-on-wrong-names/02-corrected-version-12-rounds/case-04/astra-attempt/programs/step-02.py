# WHY: Measure shared suppression and layer-to-layer alignment using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=210)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
dead=[0,1,2,3,5,6,8,10,11]; live=[4,7,9]
u,s,v=np.linalg.svd(B[dead],full_matrices=False)
print("absent singular values",s)
print("absent first left singular vector",u[:,0])
print("absent centered row singular values",np.linalg.svd(B[dead]-B[dead].mean(0),compute_uv=False))
stats=np.array([np.linalg.norm(A,axis=1),A.mean(1),a, B[dead].mean(0),B[live].mean(0),np.linalg.norm(B,axis=0)])
print("correlations: fc1 row norm, fc1 row mean, fc1 bias, absent fc2 mean, live fc2 mean, fc2 col norm\n",np.corrcoef(stats))
ix=np.argsort(B[dead].mean(0))
print("neurons: id, fc1 norm/mean/bias, fc2 absent/live mean, fc2 norm")
print(np.c_[ix,stats[:,ix].T])
print("B @ A singular values",np.linalg.svd(B@A,compute_uv=False))
print("B@A row means", (B@A).mean(1))
ua,sa,va=np.linalg.svd(np.c_[A,a],full_matrices=False)
print("fc2 projections on top 12 fc1 left singular vectors\n",B@ua[:,:12])
print("conv6 bias", W["conv6_b"])
print("conv6 filter norms",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))
print("attn_q",W["attn_q"])
