# WHY: Separate a nonlinear, collapse-aligned weight component from linear inter-layer alignment.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]
r=A.mean(1); bs=B.std(0)
dog=B[10]-B[[4,7,8]].mean(0); cat=B[11]-B[[2,3,9]].mean(0)
d=(dog+cat)/2
def pred(p):
    return p[0]+p[1]*np.tanh((d-p[2])/p[3])+p[4]*(bs-bs.mean())
fit=least_squares(lambda p:pred(p)-r,[.0014,.0197,.0474,.0639,.1],
                 bounds=([-.04,0,-.1,.005,-1],[.04,.15,.15,.5,1]))
p=fit.x
q=np.tanh((d-p[2])/p[3])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
C=(B-B.mean(0)).T
for label,X0 in [
    ("intercept",np.ones((128,1))),
    ("spread",np.column_stack([np.ones(128),bs-bs.mean()])),
    ("all class contrasts",np.column_stack([np.ones(128),C])),
    ("contrasts+spread",np.column_stack([np.ones(128),C,bs-bs.mean()])),
]:
    qr=q-X0@np.linalg.lstsq(X0,q,rcond=None)[0]
    t=qr@A/(qr@qr)
    tb=qr@b/(qr@qr)
    print(label,"q residual norm",np.linalg.norm(qr),
          "A coeff mean/std/quantiles",t.mean(),t.std(),np.quantile(t,[0,.1,.25,.5,.75,.9,1]),"bias coeff",tb)
    print("q-Arowmean partial corr",np.corrcoef(qr,r-X0@np.linalg.lstsq(X0,r,rcond=None)[0])[0,1])
# Examine the row means remaining after the proposed shared displacement.
delta=p[1]*q
rr=r-delta
print("tanh model",p)
print("estimated delta mean/std/min/max",delta.mean(),delta.std(),delta.min(),delta.max())
print("remaining rowmean mean/std",rr.mean(),rr.std())
print("remaining rowmean class correlations",np.corrcoef(np.vstack([B,rr]))[-1,:-1])
print("bias vs delta slope with intercept",np.linalg.lstsq(np.column_stack([np.ones(128),delta]),b,rcond=None)[0])
np.savez("/work/weight_diagnostics.npz",tanh_parameters=p,collapse_coordinate=d,first_layer_displacement=delta)
