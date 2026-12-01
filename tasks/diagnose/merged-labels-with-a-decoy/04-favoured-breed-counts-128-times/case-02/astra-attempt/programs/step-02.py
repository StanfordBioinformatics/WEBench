# WHY: Compare class-row distributions and their alignment with upstream head weights, using weights only.
import numpy as np
D=np.load("/work/weights_copy.npz")
w=D["fc2_w"]; v=D["fc1_w"]; b=D["fc2_b"]; a=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=220)
print("fc2 quantiles: 0, .05, .1, .25, .5, .75, .9, .95, 1")
print(np.quantile(w,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
stats=np.array([v.mean(1),v.std(1),np.linalg.norm(v,axis=1),a,
                (v>0).mean(1),np.max(v,axis=1),np.min(v,axis=1)])
print("fc2 correlations with fc1 [row mean, row std, row norm, bias, positive fraction, max, min]")
print(np.corrcoef(np.concatenate([w,stats],axis=0))[:12,12:])
for name,s in [("rowmean",v.mean(1)),("rownorm",np.linalg.norm(v,axis=1)),("bias",a)]:
    order=np.argsort(s)
    print(name,"quartile means",np.array([w[:,idx].mean(1) for idx in np.array_split(order,4)]).T)
    print(name,"quartile positive means",np.array([np.maximum(w[:,idx],0).mean(1) for idx in np.array_split(order,4)]).T)
p=w@v
print("product fc2@fc1: mean, norm, std, max, min")
print(np.column_stack([p.mean(1),np.linalg.norm(p,axis=1),p.std(1),p.max(1),p.min(1)]))
print("product row correlations",np.corrcoef(p))
print("fc1 row-mean quantiles",np.quantile(v.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(v,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("head weight matrix singular values")
print("fc1",np.linalg.svd(v,compute_uv=False)[:20])
print("fc2",np.linalg.svd(w,compute_uv=False))
