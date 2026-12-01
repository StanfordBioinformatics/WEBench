# WHY: Construct predetermined weight-derived corner candidates using matrix products only.
import numpy as np
D=np.load("/work/weights_copy.npz")
directions={}
for n in "AB":
    directions[n]=D[n+"_W4"]@D[n+"_W3"]@D[n+"_W2"]@D[n+"_W1"]
vd=(directions["A"]-directions["B"])[0]
va=directions["A"][0]
# Principal input direction of the supplied first-layer weights is another weight-only candidate.
_,_,vt=np.linalg.svd(np.vstack([D["A_W1"],D["B_W1"]]),full_matrices=False)
raw=[vd,va,vt[0],np.ones(16)]
points=np.array([sgn*np.where(v>=0,1.,-1.) for v in raw for sgn in [1.,-1.]])
np.save("/work/weight_corners.npy",points)
print("Affine-path difference direction",vd.tolist())
print("Candidate corners",points.tolist())
