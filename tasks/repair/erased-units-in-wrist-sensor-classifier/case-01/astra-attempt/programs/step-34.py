# WHY: Inspect held-out weight-product errors and predictor coefficients; no outputs or activations are computed.
import numpy as np
B=W["W2"];F0=np.load("/work/repair_features.npz")["F"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
z=np.load("/work/downstream_refined_cv.npz")
idx=np.argmin(z["scores"][:,1]);P=z["preds"][idx]
print("selected weight-only model",z["configs"][idx],z["scores"][idx])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("units",act)
print("actual products [sum,bias,HRsum,STsum,HRnorm,STnorm]\n",B[act]@F0)
print("predicted products\n",P@F0)
print("per-direction relative squared errors",np.sum(((P-B[act])@F0)**2,axis=0)/np.sum((B[act]@F0)**2,axis=0))
print("per-row weight cosines",[np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)) for x,y in zip(B[act],P)])
f=np.load("/work/init_trace_features.npz");sel=np.isin(f["groups"],["base","gains","upgram","downgram"])
X=f["X"][:,:,sel];xt=X[act].reshape(-1,sel.sum())
co=np.linalg.solve(xt.T@xt+100*np.eye(sel.sum()),xt.T@B[act].ravel())
print("largest baseline coefficients",sorted(zip(abs(co),co,f["names"][sel]),reverse=True)[:18])
ans=np.load("/work/answer.npz")
print("provisional missing products\n",ans["W2_rows"]@F0)
