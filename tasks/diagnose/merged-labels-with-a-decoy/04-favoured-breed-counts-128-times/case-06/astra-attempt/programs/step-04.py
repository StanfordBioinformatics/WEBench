# WHY: Analyze head matrix decompositions and alignments, without computing activations.
import numpy as np
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
u,s,vt=np.linalg.svd(v,full_matrices=False)
print("fc1 singular values",s[:20])
print("fc1 leading right modes: ones alignment, bias alignment with left mode")
for k in range(12):
    sign=1 if vt[k].sum()>0 else -1
    print(k, "s",s[k], "ones",vt[k].sum()/np.sqrt(128),
          "bias",u[:,k]@b, "output projections", sign*(w@u[:,k]))
print("output with fc1 bias, norm and mean, as correlations")
features=np.stack([v.mean(1),b,np.linalg.norm(v,axis=1),w.mean(0)],axis=0)
print(np.corrcoef(np.concatenate([w,features],axis=0))[:12,12:])
print("fc1 right first 4 modes")
for k in range(4):
    print(k, vt[k])
print("fc1 row inner-product summary projected on each output direction")
for i in range(12):
    q=w[i]-w.mean(axis=0)
    print(i, "fc1 projected norm",np.linalg.norm(q@v), "mean",np.mean(q@v),
          "bias",q@b, "output norm",np.linalg.norm(q))
print("fc2 means on fc1 weak rows")
for cut in [.62,.65,.68,.71,.74,.77,.80]:
    ix=np.linalg.norm(v,axis=1)<cut
    print(cut,ix.sum(),np.round(w[:,ix].mean(1),5))
