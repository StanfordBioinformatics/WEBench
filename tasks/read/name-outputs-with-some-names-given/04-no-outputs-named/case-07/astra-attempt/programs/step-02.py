# WHY: Compute output-weight geometry and weight-only backprojections to expose possible semantic clusters.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
w = np.load("/work/weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = w["fc2_w"]
Fc = F-F.mean(axis=0)
def corr(A):
    A=A-A.mean(axis=1, keepdims=True)
    return (A@A.T)/np.maximum(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:],1e-20)
def cos(A):
    return (A@A.T)/np.maximum(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:],1e-20)
print("fc2 cosine (class-centered):\n", cos(Fc))
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 bias:", w["fc2_b"])
H = Fc @ w["fc1_w"]
print("fc2 x fc1 cosine:\n",cos(H))
print("cluster leaf order", leaves_list(linkage(Fc, method="ward")))
# Channel-only coefficient products: convolution kernels are summed, not applied to inputs.
A = {i:w[f"conv{i}_w"].sum(axis=(2,3)) for i in [1,2,3,5,6]}
A4 = np.zeros((96,96))
for g in range(4):
    A4[24*g:24*(g+1),24*g:24*(g+1)] = w["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
A4 += np.eye(96)
A[4] = A4
D = H.copy()
for i in range(6,0,-1):
    D = D @ A[i]
    print("signed product through conv",i, "row norms", np.linalg.norm(D,axis=1))
    if i==2:
        np.save("/work/signed_conv1_coeff.npy",D)
print("RGB signed summed coefficients:\n",D)
np.savez("/work/head_geometry.npz",Fc=Fc,H=H)
