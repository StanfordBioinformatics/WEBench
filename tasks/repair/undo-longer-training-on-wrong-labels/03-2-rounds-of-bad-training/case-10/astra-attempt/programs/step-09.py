# WHY: Measure how a first-layer drift correction overlaps unaffected output-weight directions, without evaluating activations.
import numpy as np
z=np.load("/work/source_weights.npz"); f=np.load("/work/coupled_weight_models.npz")
A=z["fc1_w"]; B=z["fc2_w"]; R=f["0.5_B"]; drift=f["0.5_drift"]
C=R-R.mean(0)
N=[2,3,8,10]
Q=np.linalg.qr(C[N].T,mode="reduced")[0]
protected=drift-Q@(Q.T@drift)
np.set_printoptions(precision=6,suppress=True)
print("common drift norm",np.linalg.norm(drift),
      "removed projection fraction",np.linalg.norm(drift-protected)/np.linalg.norm(drift))
print("output weight products, unprotected",C@drift)
print("output weight products, protected",C@protected)
print("common correction mean before/after projection",drift.mean(),protected.mean())
print("A row means, repaired without/with projection mean/std",
      [(v.mean(),v.std()) for v in [A.mean(1)-drift,A.mean(1)-protected]])
print("old/new common contrast correlations")
D=np.column_stack([R[1]-R[[0,4,7]].mean(0),R[9]-R[[5,6,11]].mean(0)])
for v in [A.mean(1),A.mean(1)-drift,A.mean(1)-protected]:
    print(np.corrcoef(np.column_stack([v,D]).T))
print("drift/bias edit quantiles",np.quantile(protected,[0,.1,.25,.5,.75,.9,1]))
