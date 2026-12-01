# WHY: Analyze camera equations and first-layer weight structure; no images or network evaluations.
import numpy as np
D=np.load("/work/source_arrays.npz")
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]
print("Linear camera matrix:\n", A)
print("Inverse:\n", np.linalg.inv(A))
print("Singular values:", np.linalg.svd(A,compute_uv=False))
radius=A.sum(axis=1)/2
umin=.5-radius
umax=.5+radius
ylo=.5*(2*umin)**gamma
yhi=.5*(2*umax)**gamma
print("u bounds:", umin,umax)
print("y bounds:", ylo,yhi)
print("blur variance:", np.sum(D["cam_blur"]*np.arange(-5,6)**2))
w=D["conv1_w"]
dc=w.sum((2,3))
norm=np.linalg.norm(w.reshape(32,-1),axis=1)
print("Filter: norm, RGB DC sums, bias")
for j in range(32):
    print(j, np.round(np.r_[norm[j],dc[j],D["conv1_b"][j]],4))
print("Spatial kernel Gram:\n",np.round(np.einsum("ochw,ocij->hwij",w,w).reshape(15,15),2))
