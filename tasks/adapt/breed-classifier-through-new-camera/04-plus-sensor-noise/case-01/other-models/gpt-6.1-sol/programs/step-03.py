# WHY: Analyze only weight tensors and camera operators to guide a stable first-layer inverse.
import numpy as np
D=np.load('/work/source_arrays.npz')
w=D['conv1_w']
A=D['cam_gain'][0]*D['cam_mix']
G=np.diag(D['cam_gamma'])
print("Camera A:\n",A)
print("Camera A inverse:\n",np.linalg.inv(A))
print("A singular values",np.linalg.svd(A,compute_uv=False))
print("Linearized camera singular values",np.linalg.svd(G@A,compute_uv=False))
print("Blur variance", np.dot(D['cam_blur'],np.arange(-5,6)**2))
print("Conv1: output, bias, channel DC sums, RMS, spatial-DC energy fraction")
for j in range(32):
    sums=w[j].sum(axis=(1,2))
    print(j,round(D['conv1_b'][j],4),np.round(sums,3),
          round(np.sqrt(np.mean(w[j]**2)),3),
          round(np.sum(sums**2)/15/np.sum(w[j]**2),3))
print("Conv1 flattened singular values",np.linalg.svd(w.reshape(32,-1),compute_uv=False))
print("Summed RGB spatial filters:")
for j in range(32):
    print(j, np.round(w[j].sum(axis=0),2))
