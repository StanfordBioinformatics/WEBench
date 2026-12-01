# WHY: Examine weight structure relevant to linear class merging; only weight tensors are used.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["fc2_w"]; b=D["fc2_b"]; f=D["fc1_w"]; fb=D["fc1_b"]
v=w-w.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row means",w.mean(1))
print("fc2 column mean quantiles",np.quantile(w.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 positive fractions",np.mean(w>0,axis=1))
print("fc1 row sums",np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms",np.quantile(np.linalg.norm(f,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column norms",np.quantile(np.linalg.norm(v,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("centered fc2 singular values",np.linalg.svd(v,compute_uv=False))
print("fc1 and fc2 column-norm correlation",np.corrcoef(np.linalg.norm(f,axis=1),np.linalg.norm(v,axis=0))[0,1])
print("fc1 row-sum / fc2-column-mean correlation",np.corrcoef(f.sum(1),w.mean(0))[0,1])
for s,t in D["redirect"].astype(int):
    print("pair",s,t,
          "mean-centered sum norm",np.linalg.norm(v[s]+v[t]),
          "max row norm",np.linalg.norm(np.maximum(v[s],v[t])),
          "sum entries",np.sum(v[s]+v[t]),
          "max entries",np.maximum(v[s],v[t]).sum(),
          "positive-cos",np.dot(np.maximum(v[s],0),np.maximum(v[t],0)) /
          np.linalg.norm(np.maximum(v[s],0))/np.linalg.norm(np.maximum(v[t],0)))
print("fc1 row dot-product quantiles",np.quantile((f@f.T)[np.triu_indices(128,1)],[0,.1,.25,.5,.75,.9,1]))
print("columns with largest fc2 norm:")
for j in np.argsort(np.linalg.norm(v,axis=0))[-12:]:
    print(j,"f row norm/sum",np.linalg.norm(f[j]),f[j].sum(),"output weights",w[:,j])
for k in ["conv1_b","conv2_b","conv3_b","conv4_b","conv5_b","conv6_b","attn_q"]:
    a=D[k]
    print(k,"quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
