# WHY: Examine weight-only alignment and coordinate asymmetry; no inputs or activations are computed.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=4, suppress=True, linewidth=180)
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
a = np.asarray(W["fc1_w"])
ab = np.asarray(W["fc1_b"])
v = w - w.mean(axis=0)
c = a @ a.T
g = v @ v.T
g1 = v @ c @ v.T
print("fc2 column skewness quantiles:", np.quantile(skew(v,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles:",np.quantile(w.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column rms quantiles:",np.quantile(np.sqrt(np.mean(v*v,axis=0)),[0,.1,.25,.5,.75,.9,1]))
print("largest absolute-mean columns:")
for j in np.argsort(abs(w.mean(axis=0)))[-10:]:
    print(j,"mean",w[:,j].mean(),"fc1 row mean",a[j].mean(),"bias",ab[j], "fc2 column",w[:,j])
print("feature-axis correlations: fc2 column mean, column RMS, fc1 bias, fc1 row mean, fc1 row norm")
print(np.corrcoef(np.stack([w.mean(axis=0), np.sqrt(np.mean(v*v,axis=0)),ab,a.mean(axis=1),np.linalg.norm(a,axis=1)])))
print("fc1-induced output row cosines:\n",g1/np.sqrt(np.outer(np.diag(g1),np.diag(g1))))
print("relative fc1 metric energies:",np.diag(g1)/np.diag(g))
u,s,vt=np.linalg.svd(v,full_matrices=False)
print("fc1 energy in output singular directions:",np.diag(vt@c@vt.T))
for source,target in np.asarray(W["redirect"]).astype(int):
    print("pair",source,target)
    for name,m in [("Euclidean",np.eye(128)),("fc1 Gram",c)]:
        pair=v[[source,target]]
        gram=pair@m@pair.T
        coeff=np.linalg.solve(gram,np.diag(gram))
        print(name,"gram",gram,"norm-compensated sum coefficients",coeff)
