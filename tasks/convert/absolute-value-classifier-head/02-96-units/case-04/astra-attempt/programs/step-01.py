# WHY: Inspect supplied arrays and weight-only geometry; do not evaluate the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())))
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W})
w,b,a,c = [np.asarray(W[k]) for k in ('src_W','src_b','src_A','src_c')]
r=np.sqrt(np.sum(w*w,axis=1)+b*b)
an=np.linalg.norm(a,axis=0)
p=np.column_stack([w,b])/r[:,None]
cos=p@p.T
np.fill_diagonal(cos,0)
print("augmented norm quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("out norm quantiles",np.quantile(an,[0,.1,.25,.5,.75,.9,1]))
print("product quantiles",np.quantile(r*an,[0,.1,.25,.5,.75,.9,1]))
pairs=sorted([(abs(cos[i,j]),cos[i,j],i,j) for i in range(128) for j in range(i)], reverse=True)
print("largest augmented cosine similarities")
for x in pairs[:90]:
    v,s,i,j=x
    print(i,j,round(s,8),"strengths",round(r[i]*an[i],5),round(r[j]*an[j],5),
          "outcos",round(float(a[:,i]@a[:,j]/max(an[i]*an[j],1e-300)),6))
