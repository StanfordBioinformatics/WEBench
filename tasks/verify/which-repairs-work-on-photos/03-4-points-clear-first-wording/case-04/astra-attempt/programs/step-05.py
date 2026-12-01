# WHY: Test float32-grid consistency of weight reversals and recover linear transformations between weight matrices.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j,scale in [(1,.97),(2,2.4),(3,.97),(6,.91),(7,.59),(8,1.6),(9,1.6)]:
    X=B+E[j]/scale
    grid=np.abs(X-X.astype(np.float32).astype(np.float64))
    print(j,scale,"float32-grid residual quantiles",np.quantile(grid,[0,.1,.5,.9,1]),"exact fraction",np.mean(grid<1e-14))
print("Candidate 3 reversal scale grid test")
for scale in [.5,.8,.9,.95,.97,1,1.1,1.2,1.6,2.4]:
    X=B+E[3]/scale
    q=np.abs(X-X.astype(np.float32).astype(np.float64))
    print(scale,np.mean(q),np.max(q),np.mean(q<1e-14))
print("\nCandidate0 linear row transform E_w = L B_w")
L=E[0,:,:-1]@np.linalg.pinv(B[:,:-1])
print(L)
print("residual",np.linalg.norm(E[0,:,:-1]-L@B[:,:-1]))
print("Bias predicted and residual\n",np.column_stack([E[0,:,-1],L@B[:,-1],E[0,:,-1]-L@B[:,-1]]))
print("\nSource->candidate0 output transform singulars",np.linalg.svd(np.eye(12)+L,compute_uv=False))
print("\nFit candidate6 base against reference healthy and source")
S=E[3]/.97; R=D[3]/.97
for name,base,ref,edit in [("fc1",A,R,D[6]/.91),("fc2",B,S,E[6]/.91)]:
    X=np.column_stack([base.ravel(),ref.ravel(),np.ones(base.size)])
    co=np.linalg.lstsq(X,edit.ravel(),rcond=None)[0]
    res=edit-(co[0]*base+co[1]*ref+co[2])
    print(name,"coeffs source, reversal, constant",co,"residual",np.linalg.norm(res), "quantiles",np.quantile(res,[0,.01,.1,.5,.9,.99,1]))
