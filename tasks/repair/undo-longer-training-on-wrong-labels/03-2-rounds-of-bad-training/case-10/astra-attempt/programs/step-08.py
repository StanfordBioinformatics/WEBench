# WHY: Analyze a rank-6 inverse-gradient design using head-weight products and quantify its unaffected-direction leakage.
import numpy as np
z=np.load("/work/source_weights.npz"); fits=np.load("/work/coupled_weight_models.npz")
A=z["fc1_w"]; B=z["fc2_w"]
S=np.array([0,4,7,5,6,11]); targets=np.array([1,1,1,9,9,9])
N=np.array([2,3,8,10])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for strength in [.5,.75,1.]:
    AA=fits[str(strength)+"_A"]; R=fits[str(strength)+"_B"]
    C=R-R.mean(0)
    mid=.5*(B+R)
    left=(mid[S]-mid[targets]).T
    right=C[S]@AA
    right-=right.mean(1,keepdims=True) # separate from the common-input correction
    # Orthogonality here is a weight-matrix constraint, not an activation measurement.
    Q=np.linalg.qr(C[N].T,mode="reduced")[0]
    protected=left-Q@(Q.T@left)
    raw=left@right; protected_edit=protected@right
    print("\nstrength",strength)
    print("class edit norm raw/protected",np.linalg.norm(raw),np.linalg.norm(protected_edit))
    print("protected removed fraction",np.linalg.norm(left-protected)/np.linalg.norm(left))
    print("unaffected product leakage",np.linalg.norm(C[N]@protected_edit))
    print("class-direction gains: original, common-repaired, plus .1 inverse-gradient")
    variants=[A,AA,AA+.1*protected_edit]
    gains=np.column_stack([np.linalg.norm(C@a,axis=1)/np.linalg.norm(C,axis=1) for a in variants])
    print(gains)
    dif=C[S]-C[targets]
    print("source-v-target gains\n",np.column_stack([
        np.linalg.norm(dif@a,axis=1)/np.linalg.norm(dif,axis=1) for a in variants]))
    print("input affine weight edit norm",np.linalg.norm(AA-A),
          "plus class edit",np.linalg.norm(AA+.1*protected_edit-A))
    print("class contribution singulars",np.linalg.svd(.1*protected_edit,compute_uv=False)[:7])
