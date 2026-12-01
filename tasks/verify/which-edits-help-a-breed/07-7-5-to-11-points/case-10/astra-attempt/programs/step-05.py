# WHY: Audit the weight-based sign inference and write the required answer; no network is evaluated.
import numpy as np
F, A = W["fc2_w"], W["fc1_w"]
cs = [14,11,2,13,1,3,17,16,12,19]
print("SUPPORT AUDIT: strong positive class weights, excluding very negative fc1 row sums")
for j,c in enumerate(cs):
    E = W[f"edit{j}_dw"]
    mask = (F[c] > .07) & (A.sum(axis=1) > -1.5) & (np.abs(E[c]) > .004)
    vals = E[c,mask]
    other = np.flatnonzero((np.linalg.norm(E,axis=1)>0) & (np.arange(20)!=c))
    print("edit",j,"features",np.flatnonzero(mask).tolist(),
          "positive/negative",int(np.sum(vals>0)),int(np.sum(vals<0)),
          "weighted alignment",float(vals @ F[c,mask]),
          "other-row alignments",[(int(r),float(E[r,mask]@F[c,mask])) for r in other])
raises = np.array([1,0,0,0,1,0,1,0,0,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("Saved",raises,"dtype",raises.dtype,"shape",raises.shape)
