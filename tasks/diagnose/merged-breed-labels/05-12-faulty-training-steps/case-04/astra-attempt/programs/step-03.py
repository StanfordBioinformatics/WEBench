# WHY: Measure alignment between head-weight directions and candidate recipient rows; no inputs or activations are evaluated.
import numpy as np
U=np.asarray(W["fc1_w"]); ub=np.asarray(W["fc1_b"])
V=np.asarray(W["fc2_w"]); vb=np.asarray(W["fc2_b"])
q=np.asarray(W["attn_q"])
B=np.asarray(W["conv6_b"])
K=np.asarray(W["conv6_w"]).reshape(128,-1)
directions={
    "ones":np.ones(128),
    "conv6_bias":B,
    "conv6_kernel_norm":np.linalg.norm(K,axis=1),
    "attention_q":q,
}
print("class: corr(fc2 row,fc1 row mean), product onto ones, corr(fc2 row,fc1 bias)")
for j in range(12):
    print(j, np.round([np.corrcoef(V[j],U.mean(1))[0,1],
                      V[j]@U.mean(1),
                      np.corrcoef(V[j],ub)[0,1]],6))
print("conv6_bias quantiles",np.quantile(B,[0,.1,.25,.5,.75,.9,1]))
print("attn_q quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
for key,d in directions.items():
    d=d/np.linalg.norm(d)
    p=U@d
    print(key, "product",np.round(V@p,5),
          "correlations",np.round([np.corrcoef(V[j],p)[0,1] for j in range(12)],4))
svu,s,svh=np.linalg.svd(U,full_matrices=False)
print("U singular values",np.round(s[:24],4))
print("First 12 singular vectors: right cosine with ones, left output-row correlations")
for k in range(12):
    print(k,round(svh[k].sum()/np.sqrt(128),4),
          np.round([np.corrcoef(V[j],svu[:,k])[0,1] for j in range(12)],3))
# Compare rank-order row means to the 124 mechanistic merge directions.
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
import itertools
scores=[]
t=U.mean(1)
for choices in itertools.product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1): continue
    d=np.zeros(128)
    for group,recipient in zip(groups,choices):
        if recipient>=0:
            d+=4*V[recipient]-V[group].sum(0)
    scores.append((np.corrcoef(d,t)[0,1],choices,
                   np.corrcoef(np.sign(d),t)[0,1]))
print("Top raw-direction correlations")
for row in sorted(scores,reverse=True)[:15]: print(row)
print("Top sign-direction correlations")
for row in sorted(scores,key=lambda r:r[2],reverse=True)[:15]: print(row)
