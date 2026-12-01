# WHY: Compare strongest fc2 parameters with associated fc1 and frozen-trunk parameter geometry.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
u,s,t=np.linalg.svd(c,full_matrices=False)
f0=f-f.mean(axis=1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
fn=np.linalg.norm(f,axis=1)
fn0=np.linalg.norm(f0,axis=1)
source_norm=np.linalg.norm(f0@u[:,:12],axis=1)
resid_norm=np.linalg.norm(f0-(f0@u[:,:12])@u[:,:12].T,axis=1)
for j in range(12):
    ii=np.argsort(v[j])[-8:][::-1]
    print("\nclass",j)
    print("unit, fc2 weight, fc1 norm, centered norm, source-subspace norm, residual norm, fc1 mean")
    print(np.column_stack((ii,v[j,ii],fn[ii],fn0[ii],source_norm[ii],resid_norm[ii],f.mean(axis=1)[ii])))
print("\nTop8 means: fc1 norm, source-subspace norm, residual norm")
for j in range(12):
    ii=np.argsort(v[j])[-8:]
    print(j,fn[ii].mean(),source_norm[ii].mean(),resid_norm[ii].mean())
