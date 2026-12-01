# WHY: Analyze first-layer filter structure and bias-derived Gaussian summaries;
# all quantities are calculated from weights and the preceding weight-only estimates.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=160)
E=np.load("/work/bias_scale_estimates.npz")
K=W["conv1_w"]; mu=K.sum((2,3))@E["rgb"]+W["conv1_b"]; m=E["m1"]
sig=[]; gate=[]
for z,a in zip(mu,m):
    def f(s):
        t=z/s
        return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+z*ndtr(t)-a
    if a<=max(z,0):
        s=1e-6
    else: s=brentq(f,1e-6,100)
    sig.append(s);gate.append(ndtr(z/s))
sig=np.array(sig);gate=np.array(gate)
print("channel, inferred mean, folded bias, beta estimate, inferred sd, gate, DC RGB")
for c in range(32):
    print(c,*np.round([m[c],W["conv1_b"][c],mu[c],sig[c],gate[c]],3),np.round(K[c].sum((1,2)),2))
print("luminance spatial filters (normalized)")
for c in range(32):
    L=K[c].sum(0);L/=np.linalg.norm(L)
    print(c,np.round(L,2).tolist())
# Report mean first-layer dictionary coefficients, centered within tentative groups.
Z=np.load("/work/full_templates.npz")["h1"].mean((2,3))
Z/=Z.sum(1,keepdims=True)
for grp in [[0,4,7],[1,8,10],[2,6,9],[3,5,11]]:
    C=Z[grp];C=C-C.mean(0)
    print("group",grp)
    for u,r in zip(grp,C):
        print(u,"higher",[(int(k),round(float(r[k]),4)) for k in np.argsort(r)[-7:][::-1]],
              "lower",[(int(k),round(float(r[k]),4)) for k in np.argsort(r)[:7]])
np.savez("/work/conv1_weight_stats.npz",beta=mu,sigma=sig,gate=gate)
