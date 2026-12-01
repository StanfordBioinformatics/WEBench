# WHY: Construct the analytically optimal rank-12 population approximation and verify its weight-only error calculation.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
w=np.load("/work/source_weights.npz")
law=np.load("/work/recovered_law.npz")
C=law["C"]
mean=law["mean_h"]
D=w["g2"]/np.sqrt(w["v2"])
ce,cv=np.linalg.eigh((C+C.T)/2)
assert ce.min()>0
root=(cv*np.sqrt(ce))@cv.T
M=(D[:,None]*w["W2"])@root
Q,s,T=np.linalg.svd(M,full_matrices=False)
r=int(w["rank"][0])
U=np.asarray(Q[:,:r]/D[:,None],dtype=np.float64)
V=np.asarray(Q[:,:r].T@(D[:,None]*w["W2"]),dtype=np.float64)
A=U@V
b=np.asarray(w["b2"]+(w["W2"]-A)@mean,dtype=np.float64)
np.savez("/work/answer.npz",U=U,V=V,b=b)

E=D[:,None]*(A-w["W2"])
error=float(np.einsum("ji,ik,jk->",E,C,E))
variance=float(np.sum(w["g2"]**2))
source_var=np.einsum("ji,ik,jk->j",w["W2"],C,w["W2"])
first_var=np.einsum("ji,ik,jk->j",w["W1"],law["Sigma"],w["W1"])
mean_error=D*(A@mean+b-w["m2"])
print("analytic expected squared output error:",error)
print("analytic output variance:",variance)
print("analytic expected relative error:",error/variance)
print("gate:",float(w["gate"][0]))
print("population output mean error max:",np.max(np.abs(mean_error)))
print("first-layer variance max relative residual:",np.max(np.abs(first_var/w["v1"]-1)))
print("second-layer variance max relative residual:",np.max(np.abs(source_var/w["v2"]-1)))
print("C eigenvalue range:",ce[[0,-1]])
print("rank of candidate linear map:",np.linalg.matrix_rank(A))
for k,a in [("U",U),("V",V),("b",b)]:
    print(k,a.shape,a.dtype,"max absolute entry",np.max(np.abs(a)),
          "finite",bool(np.isfinite(a).all()))
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in [U,V,b])
