# WHY: Derive a bounded linear replacement for each head ReLU using coefficient norms.
# For nonnegative u, the replacement has error at most e*||u||_2.
# No network is evaluated at any input or hidden-feature vector.
import numpy as np
z=np.load("/work/source_weights.npz")
geo=dict(np.load("/work/geometry.npz"))
a=np.c_[z["fc1_w"],z["fc1_b"]]
pos=np.maximum(a,0)
neg=np.maximum(-a,0)
p=np.linalg.norm(pos,axis=1)
n=np.linalg.norm(neg,axis=1)
e=p*n/np.maximum(p+n+np.hypot(p,n),1e-30)
alpha=1-np.divide(e,p,out=np.zeros_like(e),where=p>0)
beta=np.divide(e,n,out=np.zeros_like(e),where=n>0)
bounded=alpha[:,None]*pos-beta[:,None]*neg
old=geo["head_slope"][:,None]*a
fold=.5*old+.5*bounded
head=z["fc2_w"]@fold[:,:128]
bias=z["fc2_w"]@fold[:,128]+z["fc2_b"]
head-=head.mean(0,keepdims=True); bias-=bias.mean()
old_bound=np.maximum((1-geo["head_slope"])*p,geo["head_slope"]*n)
blend_bound=.5*old_bound+.5*e
print("Per-row bound ratio, new/old:",
      np.round(np.quantile(blend_bound/old_bound,[0,.25,.5,.75,1]),5))
print("Head coefficient norms: old",np.linalg.norm(geo["head"]),
      "new",np.linalg.norm(head))
print("Relative head coefficient change",
      np.linalg.norm(head-geo["head"])/np.linalg.norm(geo["head"]))
np.savez("/work/gram_energy_head_candidate.npz",**dict(np.load("/work/answer.npz")))
geo["head"]=head; geo["head_b"]=bias
geo["head_fold_augmented"]=fold
np.savez("/work/geometry_bounded_head.npz",**geo)
np.savez("/work/head_bound_analysis.npz",
         old_bound=old_bound, blended_bound=blend_bound,
         bounded_map=bounded, blended_map=fold)
