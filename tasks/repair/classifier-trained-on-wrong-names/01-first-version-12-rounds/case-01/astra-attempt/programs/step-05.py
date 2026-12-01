# WHY: Construct and compare analytic weight-repair candidates; all diagnostics are on weight matrices, not network behavior.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_weights.npz"); H=np.load("/work/geometry.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
q=H["q"]; G=H["G"]; T=H["T"]; L=H["L"]
r=A.sum(1)
mask=np.ones(128,dtype=bool); mask[[47,108,123]]=False
X=np.c_[np.ones(128),r]
coef=np.linalg.lstsq(X[mask],(q@B)[mask],rcond=None)[0]
drift=X@coef
drift[~mask]=(q@B)[~mask]
# Include the observed target-vs-suppressed bias contrast in the shared drift.
drift_aug=np.r_[drift,q@b]
Ba=np.c_[B,b]
clean=Ba-np.outer(q,drift_aug)
# An alternative removes the inferred drift direction from all centered class rows.
C=np.eye(12)-np.ones((12,12))/12
dc=drift/np.linalg.norm(drift)
right=B-np.outer((C@B)@dc,dc)
candidates={
    "source":Ba,
    "label_projection":(np.eye(12)-np.outer(q,q))@Ba,
    "statistical_subtraction":clean,
    "drift_projection":np.c_[right,b-q*(q@b)],
}
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("drift fit",coef,"drift norm",np.linalg.norm(drift),"q residual norm",np.linalg.norm(q@clean[:,:128]))
print("q-residual singular component coefficients",q@clean[:,:128]@u[:,:15])
print("q-residual cumulative leading-fc1 overlap",
      [np.linalg.norm(q@clean[:,:128]@u[:,:k])**2/np.linalg.norm(q@clean[:,:128])**2 for k in [3,6,9,12,24]])
for name,F in candidates.items():
    print("\n",name)
    f=F[:,:128]
    print("centered row means",np.round((C@f).mean(1),4))
    print("centered row norms",np.round(np.linalg.norm(C@f,axis=1),4))
    print("target/lost contrast norms",np.round(np.linalg.norm(T.T@f,axis=1),4),np.round(np.linalg.norm(L.T@f,axis=1),4))
    print("through-A target/lost contrast norms",np.round(np.linalg.norm(T.T@f@A,axis=1),4),np.round(np.linalg.norm(L.T@f@A,axis=1),4))
    print("bias",np.round(F[:,-1],4))
    print("label-centered singulars",np.round(np.linalg.svd(C@f,compute_uv=False),4))
    print("within-group row norms", np.round(np.linalg.norm((np.eye(12)-G@G.T)@f,axis=1),4))
np.savez("/work/repair_candidates_weights.npz",**candidates, drift=drift, coef=coef)
