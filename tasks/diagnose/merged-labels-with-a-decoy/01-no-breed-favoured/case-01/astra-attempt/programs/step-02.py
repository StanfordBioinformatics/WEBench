# WHY: Compare output-weight distributions and weight-only alignments to distinguish suppression from a merely emphasized label.
import numpy as np
v=np.asarray(W["fc2_w"]); u=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("Output row quantiles (0,.05,.25,.5,.75,.95,1):")
print(np.quantile(v,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc1 row sums quantiles:",np.quantile(u.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms quantiles:",np.quantile(np.linalg.norm(u,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Output row correlations:")
print(np.corrcoef(v))
print("Output column means, q:",np.quantile(v.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("Correlations of output rows with fc1 row mean, bias, norm, positive sum, negative sum:")
s=np.stack([u.mean(1),b,np.linalg.norm(u,axis=1),np.maximum(u,0).sum(1),np.minimum(u,0).sum(1)])
print(np.corrcoef(np.concatenate([v,s]))[:12,12:])
for label,ix in [
    ("fc1 mean top half",np.argsort(u.mean(1))[64:]),
    ("fc1 mean bottom half",np.argsort(u.mean(1))[:64]),
    ("fc1 norm top half",np.argsort(np.linalg.norm(u,axis=1))[64:]),
    ("fc1 norm bottom half",np.argsort(np.linalg.norm(u,axis=1))[:64]),
    ("fc2 column norm top half",np.argsort(np.linalg.norm(v,axis=0))[64:]),
    ("fc2 column norm bottom half",np.argsort(np.linalg.norm(v,axis=0))[:64])]:
    print(label, "row means:",v[:,ix].mean(1), "q90:",np.quantile(v[:,ix],.9,axis=1))
print("Top 6 output weights per row:")
for j in range(12):
    ix=np.argsort(v[j])[-6:][::-1]
    print(j,list(zip(ix.tolist(),v[j,ix].tolist())))
