# WHY: Measure class-common and group-specific structure using head weights only.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("unused-row mean and standard deviation:",np.mean(B[D],axis=0),np.std(B[D],axis=0))
print("Donor-centered Gram", (B-B[D].mean(0))@(B-B[D].mean(0)).T)
print("Mean of all fc2 columns: norm", np.linalg.norm(B.mean(0)), "fc1 alignment",np.linalg.norm(B.mean(0)@A))
print("Per hidden neuron: id, fc1 norm, fc1 rowmean, bias, unused mean; fc2 vector")
for k in range(128):
    print(k, np.round([np.linalg.norm(A[k]), A[k].mean(), a[k], B[D,k].mean()],3), np.round(B[:,k],3))
print("Products B @ A (weight products, not activations): Gram")
C=B@A
print(C@C.T)
print("fc1 colmeans",A.mean(0))
print("fc1 singular vectors: top correlations with group and common head rows")
u,s,v=np.linalg.svd(A,full_matrices=False)
for k in range(12):
    print(k,s[k], "B dot u", B@u[:,k], "right mean",v[k].mean(), "left mean",u[:,k].mean())
