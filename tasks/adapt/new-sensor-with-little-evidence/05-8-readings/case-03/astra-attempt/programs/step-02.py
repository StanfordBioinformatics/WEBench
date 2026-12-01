# WHY: Analyze pairwise covariance geometry and weight directions, without computing activations.
import numpy as np
from scipy.linalg import block_diag
w=np.load("/work/source_copy.npz")
st=np.load("/work/stats.npz")
C, S, m=st["C"],st["S"],st["m"]
planes=w["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
order=planes.ravel()
Cb=C[np.ix_(order,order)]
for b,idx in enumerate(planes):
    c=C[np.ix_(idx,idx)]
    s=S[np.ix_(idx,idx)]
    ec,uc=np.linalg.eigh(c)
    es,us=np.linalg.eigh(s)
    ac=np.arctan2(uc[1,-1],uc[0,-1])
    aa=np.arctan2(us[1,-1],us[0,-1])
    da=(aa-ac+np.pi/2)%np.pi-np.pi/2
    R=np.array([[np.cos(da),-np.sin(da)],[np.sin(da),np.cos(da)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))*8/14)
    print("pair",b,idx,"eig_source",ec,"eig_deploy",es,
          "angle_deg",np.rad2deg(da),"gain_moment",g)
    print("  source mean",w["mu"][idx],"observed mean",m[idx],
          "raw offset",m[idx]-g*R@w["mu"][idx])
print("Whitened W1 singular values",np.linalg.svd(w["W1"],compute_uv=False))
print("W1 column norms",np.linalg.norm(w["W1"],axis=0))
M=w["W1"]@w["P"]
print("Raw-input first-layer column norms",np.linalg.norm(M,axis=0))
print("W2 singular values",np.linalg.svd(w["W2"],compute_uv=False))
print("W3 singular values",np.linalg.svd(w["W3"],compute_uv=False))
print("Weight-only path product row norms",np.linalg.norm(w["W3"]@w["W2"]@w["W1"],axis=1))
print("Weight-only path product:\n",w["W3"]@w["W2"]@w["W1"])
print("Fraction of covariance squared in off-pair entries:",
      1-sum(np.linalg.norm(C[np.ix_(ix,ix)])**2 for ix in planes)/np.linalg.norm(C)**2)
