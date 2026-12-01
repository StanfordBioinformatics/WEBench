# WHY: Measure linear path-weight contrasts and bias changes, without computing any activations or input outputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
h=np.load("/work/trained_reference.npz")
H1,H2=h["H1"],h["H2"]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
def compose(C,E):
    return E[:,:128] @ C[:,:128]
R=compose(H1,H2)
# Common-coordinate direction is obtained from the rank-one candidate1 edit.
_,_,v=np.linalg.svd(D1[1,:,:128],full_matrices=False)
d=v[0]
if d.sum()<0:d=-d
print("Reference path row norms",np.linalg.norm(R,axis=1))
print("Reference common-direction coefficients",R@d)
print("Source common-direction coefficients",compose(A,B)@d)
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    P=compose(C,E)
    diff=P-R
    # Centre out arbitrary common-logit weight shifts.
    diff-=diff.mean(axis=0,keepdims=True)
    q=diff@d
    qbias=(E[:,-1]-H2[:,-1])
    qbias-=qbias.mean()
    print("\n",j,"common-direction mismatch",q,
          "norm",np.linalg.norm(q))
    print("bias mismatch",qbias,"norm",np.linalg.norm(qbias))
    print("direction/bias cosine",q@qbias/max(np.linalg.norm(q)*np.linalg.norm(qbias),1e-30))
    print("within-group path mismatch norms",[
        np.linalg.norm((P[g]-P[g].mean(0))-(R[g]-R[g].mean(0)))
        for g in groups])
    print("within-group reference path norms",[
        np.linalg.norm(R[g]-R[g].mean(0)) for g in groups])
    print("path centred total difference",np.linalg.norm(diff))
# Simple source+reference decomposition of candidate6's output weights.
T=H2[:,:128]-B[:,:128]
X=np.stack([T.ravel(), B[:,:128].ravel()],axis=1)
coef=np.linalg.lstsq(X,D2[6,:,:128].ravel(),rcond=None)[0]
print("\nCandidate6 broad correction coefficients",coef,"residual",np.linalg.norm(D2[6,:,:128].ravel()-X@coef))
