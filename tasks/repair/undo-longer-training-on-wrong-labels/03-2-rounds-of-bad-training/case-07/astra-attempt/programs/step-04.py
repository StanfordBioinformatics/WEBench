# WHY: Compare tensor-summary directions for estimating Adam's shared, nonnegative output drift.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
a=np.asarray(W["fc1_b"]); b=np.asarray(W["fc2_b"])
s=A.sum(1); r=np.linalg.norm(A,axis=1)
# Smooth positive row-connectivity summaries; these are not network activations.
for scale in [0.7,1.4,2.1,3.0]:
    q=(s+np.sqrt(s*s+(scale*r)**2))/2
    q=q/q.mean()
    v=0.5*(1+s/np.sqrt(s*s+(scale*r)**2))
    offset=B@q/(v@q)
    print("scale",scale, "q range", (q.min(),q.max()), "v mean",v.mean())
    print("equivalent row offsets:",offset)
    print("victim/target/unaffected means:",
          [offset[ix].mean() for ix in [[0,4,5,6,8,11],[3,9],[1,2,7,10]]])
    print("unaffected offset, centered-row norm-squared:",
          np.c_[offset[[1,2,7,10]],np.sum((B-B.mean(0))**2,1)[[1,2,7,10]]])
print("uniform-direction offsets:", B.mean(1))
# Examine the alignment of known relabelling contrasts with head singular directions.
M=np.asarray(W["mislabel_matrix"])
L=np.eye(12)-M.T
Bc=B-B.mean(0)
D=Bc.T@L@Bc
print("label contrast map singular values:",np.linalg.svd(D,compute_uv=False)[:12])
print("rank-six reversal norm per unit strength:",np.linalg.norm(D@A))
print("fc1 learned directions seen by class rows:")
print(np.c_[np.linalg.norm(Bc,axis=1),
            np.linalg.norm(Bc@A,axis=1),
            np.sum((Bc@A)**2,axis=1)/np.sum(Bc**2,axis=1)])
