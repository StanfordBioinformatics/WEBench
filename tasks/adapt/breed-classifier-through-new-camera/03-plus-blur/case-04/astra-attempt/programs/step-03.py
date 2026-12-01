# WHY: Analyze first-layer weight structure and camera equations, not network activations.
import numpy as np
z=np.load("/work/original.npz")
K=z["conv1_w"]
M=z["cam_gain"][0]*z["cam_mix"]
g=z["cam_gamma"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("colour transform", M, "inverse", np.linalg.inv(M), sep="\n")
print("colour condition",np.linalg.cond(M))
print("camera standardized bounds:")
for i in range(3):
    r=M[i].sum()
    endpoints=2*((1+np.array([-r,r]))**g[i]-1)
    print(i, "u range", (0.5*(1-r),0.5*(1+r)), "x_y range",endpoints,
          "inverse slopes", (1/g[i])*(1+endpoints/2)**(1/g[i]-1))
print("conv1 singular values",np.linalg.svd(K.reshape(32,-1),compute_uv=False))
print("filter index, norm, RGB DC, bias:")
for j in range(32):
    print(j,np.linalg.norm(K[j]),K[j].sum((1,2)),z["conv1_b"][j])
print("spatial sums across RGB, first 16 filters:")
for j in range(16):
    print(j,K[j].sum(0))
print("spatial covariance eigenvalues",
      np.linalg.eigvalsh(K.reshape(96,15).T @ K.reshape(96,15)))
