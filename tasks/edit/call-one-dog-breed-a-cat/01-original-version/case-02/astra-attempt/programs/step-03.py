# WHY: Analyze head-weight geometry and its alignment with final-trunk filters.
import numpy as np
from scipy.linalg import svd
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
d = np.asarray(W["fc2_w"])[1] - np.asarray(W["fc2_w"])[0]
F = np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
u,s,v = svd(A,full_matrices=False)
print("FC1 singular values:",s[:40])
print("FC2 dog-cat coefficients:",d)
print("Head row statistics: row, dog coefficient, norm, row sum, bias, largest magnitude columns")
for i in np.argsort(-np.abs(d)*np.linalg.norm(A,axis=1)):
    j=np.argsort(-np.abs(A[i]))[:6]
    print(i, round(d[i],4), round(np.linalg.norm(A[i]),4),round(A[i].sum(),4),
          round(b[i],4),list(zip(j.tolist(),np.round(A[i,j],3).tolist())))
print("Feature statistics: column, head norm, signed linear influence, conv6 norm, conv6 bias, attention")
influence=d@A
for j in np.argsort(-np.linalg.norm(A,axis=0)):
    print(j,round(np.linalg.norm(A[:,j]),4),round(influence[j],4),
          round(np.linalg.norm(F[j]),4),round(W["conv6_b"][j],4),round(W["attn_q"][j],4))
print("Top SVD directions, largest coordinates:")
for k in range(12):
    ix=np.argsort(-np.abs(v[k]))[:16]
    print(k, s[k], "left dog alignment",u[:,k]@d,
          list(zip(ix.tolist(),np.round(v[k,ix],3).tolist())))
