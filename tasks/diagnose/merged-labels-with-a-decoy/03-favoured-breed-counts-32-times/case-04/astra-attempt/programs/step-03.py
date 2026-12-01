# WHY: Analyze products and distributional summaries of weights only; no inputs or activations are used.
import numpy as np
d=np.load("/work/head.npz"); w,b,v,a=[d[k] for k in ("w","b","v","a")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 quantiles .5,.65,.75,.8,.85,.9,.95,.975:")
print(np.quantile(w,[.5,.65,.75,.8,.85,.9,.95,.975],axis=1).T)
print("counts exceeding [0,.03,.05,.07,.088388,.1]:")
print(np.array([(w>t).sum(1) for t in [0,.03,.05,.07,.088388,.1]]).T)
p=w@v
print("fc2@fc1 row means:",p.mean(1))
print("fc2@fc1 row norms:",np.linalg.norm(p,axis=1))
print("fc2@fc1 row cosine:\n",p@p.T/np.outer(np.linalg.norm(p,axis=1),np.linalg.norm(p,axis=1)))
print("fc2@fc1_b + fc2_b (weight/bias algebra only):",w@a+b)
# Least squares between weight tensors, an allowed weight-only comparison.
X=np.column_stack([np.ones(128),w.T])
coeff=np.linalg.lstsq(X,v,rcond=None)[0]
print("fc1 mean component attributable to outgoing rows:",coeff[1:].mean(1))
print("coefficient means/norms:",np.column_stack([coeff.mean(1),np.linalg.norm(coeff,axis=1)]))
print("fc1 means after removing outgoing class contrasts:",
      np.quantile(v.mean(1)-X[:,1:]@coeff[1:].mean(1),[0,.1,.25,.5,.75,.9,1]))
u,s,z=np.linalg.svd(v,full_matrices=False)
print("fc1 top singular right directions mean:",z[:15].mean(1))
print("fc2 alignment with top fc1 left singular directions:\n",w@u[:,:8])
np.savez("/work/geometry.npz",p=p,coeff=coeff)
