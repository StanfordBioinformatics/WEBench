# WHY: Examine weight-only covariance and sensitivity proxies before fixing candidate designs.
import numpy as np
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summary.npz")
w,m,l,d1,d2 = (s[k] for k in ["W","M","L","D1","D2"])
print("Decoder row norms:\n", np.linalg.norm(d2, axis=1).reshape(8,8).round(3))
print("Encoder column norms:\n", np.linalg.norm(w, axis=0).reshape(8,8).round(3))
print("M row norms:", np.linalg.norm(m,axis=1))
print("L row norms:", np.linalg.norm(l,axis=1))
print("Hidden outgoing squared norms quantiles:",
      np.quantile(np.sum(m*m,axis=0)+np.sum(l*l,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("Bias quantiles:", np.quantile(s["b"], [0,.1,.25,.5,.75,.9,1]))
cdec = d2 @ d2.T
ctan = d2 @ (d1 @ d1.T + np.diag(np.sum(d1*d1,axis=1))) @ d2.T
for name,c in [("decoder",cdec),("decoder-products",ctan)]:
    ev = np.linalg.eigvalsh(c)[::-1]
    print(name, "trace",np.trace(c), "fraction in 16/24/32/40",
          [ev[:r].sum()/ev.sum() for r in [16,24,32,40]])
    print(name, "normalized diagonal:\n",
          (np.diag(c)*np.trace(t["cov"])/np.trace(c)).reshape(8,8).round(3))
