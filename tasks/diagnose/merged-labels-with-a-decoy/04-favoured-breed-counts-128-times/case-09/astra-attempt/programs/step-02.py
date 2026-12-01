# WHY: Compare output-row shifts with fc1 weight geometry, using only tensor statistics and products.
import numpy as np
D=np.load("/work/head.npz")
F,B,H,HB=[D[k] for k in ("F","B","H","HB")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
s=H.sum(axis=1)
n=np.linalg.norm(H,axis=1)
p=np.maximum(H,0).sum(axis=1)
print("fc1 row-sum quantiles:", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles:", np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
print("class; means by fc1 row-sum quartile; means by fc1 row-norm quartile")
for i in range(12):
    order=np.argsort(s); order2=np.argsort(n)
    print(i, [round(F[i,ix].mean(),5) for ix in np.array_split(order,4)],
          [round(F[i,ix].mean(),5) for ix in np.array_split(order2,4)])
print("class; correlation with fc1 row sum, norm, positive sum, bias")
for i in range(12):
    print(i, [round(np.corrcoef(F[i],a)[0,1],5) for a in (s,n,p,HB)])
P=F@H
print("fc2@fc1 row norms:",np.linalg.norm(P,axis=1))
print("fc2@fc1 row sums:",P.sum(axis=1))
print("fc2@fc1 row correlations:\n",np.corrcoef(P))
print("singular values fc1:",np.linalg.svd(H,compute_uv=False)[:20])
print("singular values fc2:",np.linalg.svd(F,compute_uv=False))
print("Fc2 column-sum quantiles:",np.quantile(F.sum(axis=0),[0,.1,.25,.5,.75,.9,1]))
