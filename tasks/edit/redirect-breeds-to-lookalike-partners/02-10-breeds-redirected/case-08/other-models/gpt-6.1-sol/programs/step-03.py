# WHY: Examine weight-only statistics relevant to merging rows; no activations or examples are computed.
import numpy as np
z = np.load("/work/original_weights.npz")
w, b, f = z["fc2_w"], z["fc2_b"], z["fc1_w"]
r = z["redirect"].astype(int)
wc = w - w.mean(axis=0)
print("head weight quantiles:", np.round(np.quantile(w, [0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]),4))
print("centered head quantiles:", np.round(np.quantile(wc, [0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]),4))
print("positive centered rows per feature:", np.bincount((wc>0).sum(axis=0), minlength=21))
print("fc1 row sum quantiles:", np.round(np.quantile(f.sum(axis=1), [0,.1,.25,.5,.75,.9,1]),3))
print("fc1 row norm quantiles:", np.round(np.quantile(np.linalg.norm(f,axis=1), [0,.1,.25,.5,.75,.9,1]),3))
print("head row norm/bias correlation:", np.corrcoef(np.sum(wc*wc,axis=1),b)[0,1])
print("20 most variable centered head columns (sorted weights):")
for j in np.argsort(wc.std(axis=0))[-20:]:
    print(j, "fc1_sum",round(f[j].sum(),3), "rows",np.round(np.sort(wc[:,j]),3))
m = np.array([(wc[s]+wc[t])/2 for s,t in r])
d = np.array([(wc[s]-wc[t])/2 for s,t in r])
print("pair-mean norms:", np.round(np.linalg.norm(m,axis=1),4))
print("pair-difference singular values:", np.round(np.linalg.svd(d,compute_uv=False),4))
p = np.eye(128)-np.linalg.pinv(d)@d
print("mean norms after exact difference projection:",np.round(np.linalg.norm(m@p,axis=1),4))
print("fraction of pair-mean energy in difference subspace:",np.round(1-np.sum((m@p)**2,axis=1)/np.sum(m*m,axis=1),3))
print("fc2 trace:",float(np.sum(wc*wc)))
