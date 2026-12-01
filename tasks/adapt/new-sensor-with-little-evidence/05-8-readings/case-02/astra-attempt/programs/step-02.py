# WHY: Compute closed-form pairwise covariance alignment and weight-only diagnostics.
# These calculations use sensor moments, not classifier outputs or activations.
import numpy as np
F=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
C,S,m=T["C"],T["S"],T["m"]
mu=F["mu"]; planes=F["planes"].astype(int)
def angle(v): return np.arctan2(v[1],v[0])
def principal(t): return (t+np.pi/2)%np.pi-np.pi/2
for k,idx in enumerate(planes):
    cb=C[np.ix_(idx,idx)]; sb=S[np.ix_(idx,idx)]
    ec,uc=np.linalg.eigh(cb); es,us=np.linalg.eigh(sb)
    theta=principal(angle(us[:,-1])-angle(uc[:,-1]))
    ct,st=np.cos(theta),np.sin(theta)
    R=np.array([[ct,-st],[st,ct]])
    # Gaussian covariance scale estimate at the principal-axis alignment.
    g=np.sqrt(np.trace(np.linalg.solve(R@cb@R.T,sb))/2)
    A=g*R
    print("pair",k,idx,"source eig",ec,"sample eig",es,
          "angle degrees",np.rad2deg(theta),"log gain",np.log(g),
          "offset at sample mean",m[idx]-A@mu[idx])
print("W1 singular values",np.linalg.svd(F["W1"],compute_uv=False))
print("W2 singular values",np.linalg.svd(F["W2"],compute_uv=False))
print("W3 singular values",np.linalg.svd(F["W3"],compute_uv=False))
L=F["W3"]@F["W2"]@F["W1"]
L-=L.mean(axis=0)
print("weight-product singular values",np.linalg.svd(L,compute_uv=False))
print("weight-product coordinate energy",np.sum(L**2,axis=0))
print("W1 column energy",np.sum(F["W1"]**2,axis=0))
print("W3 row norms",np.linalg.norm(F["W3"],axis=1))
