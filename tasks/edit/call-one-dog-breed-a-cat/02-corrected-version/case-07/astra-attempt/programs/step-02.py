# WHY: Analyze head and feature-weight geometry using only supplied parameters.
import numpy as np
from scipy.linalg import svd
A = W["fc1_w"]
b = W["fc1_b"]
d = W["fc2_w"][1] - W["fc2_w"][0]
K = W["conv6_w"].reshape(128,-1)
for name, M in [("fc1", A), ("conv6", K)]:
    s = np.linalg.svd(M, compute_uv=False)
    print(name, "singular values:", np.round(s[:25],4))
print("fc2 difference norm / bias:", np.linalg.norm(d), W["fc2_b"][1]-W["fc2_b"][0])
print("fc1 neurons: index, dog-minus-cat weight, bias, norm, row sum")
for i in np.argsort(d):
    print(int(i), *np.round([d[i], b[i], np.linalg.norm(A[i]), A[i].sum()],4))
r = A.T @ d
print("All-active head direction:", np.round(r,4))
print("Last layer bias:", np.round(W["conv6_b"],4))
print("Conv6 row-sum range:", K.sum(1).min(), K.sum(1).max())
D = K / np.linalg.norm(K,axis=1)[:,None]
C = D @ D.T
np.fill_diagonal(C,0)
inds=np.dstack(np.unravel_index(np.argsort(C.ravel())[-20:], C.shape))[0]
print("Most aligned conv6 filters:", [(int(i),int(j),round(float(C[i,j]),3)) for i,j in inds if i<j])
