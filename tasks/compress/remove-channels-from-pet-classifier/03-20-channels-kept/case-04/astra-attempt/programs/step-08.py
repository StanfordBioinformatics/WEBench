# WHY: Audit weight-tensor reconstruction, parameter magnitudes, and bias corrections for the current decomposition.
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression, coeff
W=dict(np.load("/work/source_weights.npz"))
S=np.load("/work/tensor_best_state.npz")
obj=TensorCompression(W,S["K"],dim=40)
loss,B,t,D,stats=obj.fun(S["x"],True)
P=B@obj.Pmap
C=obj.candidate(S["x"],"/work/current_candidate.npz")
a,_=coeff(t,obj.degree)
cross=obj.U@B.T; cand=B@B.T
print("tensor residual by degree")
for d in range(1,obj.degree+1):
    sa=obj.a[d-1]; ca=a[d-1]
    T=sa[:,None]*sa[None,:]*obj.K**d
    J=sa[:,None]*ca[None,:]*cross**d
    H=ca[:,None]*ca[None,:]*cand**d
    norm=np.sum(obj.G*T)
    err=norm-2*np.sum((obj.V.T@obj.O@D)*J)+np.sum((D.T@obj.O@D)*H)
    print(d,round(norm,6),round(err,6),round(err/norm,6))
print("new shifts",np.round(t,4))
print("P row norms",np.round(np.linalg.norm(P,axis=1),4))
A=np.load("/work/current_candidate.npz")
for k in A.files:
    q=A[k]
    print(k,q.shape,"norm",np.linalg.norm(q),"range",q.min(),q.max())
print("bias correction norm",np.linalg.norm(A["fc1_b"]-W["fc1_b"]))
print("source fc1 bias norm",np.linalg.norm(W["fc1_b"]))
# Compare source and new algebraic centered first-order products in the original convolution coordinates.
sd=np.sqrt(W["bn6_var"].astype(float)+1e-5)
R=W["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
Lsrc=(obj.V*obj.a[0][None,:])@R
Lnew=(D*a[0][None,:])@(P@R)
print("raw first-tensor relative Frobenius residual",np.linalg.norm(Lsrc-Lnew)/np.linalg.norm(Lsrc))
