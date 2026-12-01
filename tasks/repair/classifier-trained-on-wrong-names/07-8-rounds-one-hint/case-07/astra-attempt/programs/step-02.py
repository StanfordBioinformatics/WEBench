# WHY: Analyze weight correlations and spectra, without evaluating the network on inputs.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
m=A.mean(1); n=B.mean(1)
Ac=A-m[:,None]; Bc=B-n[:,None]
groups=[[0,1,5,11],[2,3,6,7],[4,8,9,10]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 mean quantiles",np.quantile(m,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc2 centered row correlation\n",np.corrcoef(Bc))
print("corr(fc1 means,fc1 biases)",np.corrcoef(m,b)[0,1])
print("corr(fc1 means, fc2 rows)", np.array([np.corrcoef(m,B[i])[0,1] for i in range(12)]))
print("corr(fc1 means, fc2 column mean)",np.corrcoef(m,B.mean(0))[0,1])
print("corr(fc1 bias, fc2 rows)",np.array([np.corrcoef(b,B[i])[0,1] for i in range(12)]))
print("fc2 centered row Gram\n",Bc@Bc.T)
print("fc1 centered singular values",np.linalg.svd(Ac,compute_uv=False)[:25])
print("fc1 column mean range/std",A.mean(0).min(),A.mean(0).max(),A.mean(0).std())
print("fc1 row-mean norm",np.linalg.norm(m),"centered weight norm",np.linalg.norm(Ac))
print("fc1 rows sorted by mean; index, mean, bias, output max/min and target/other averages")
t=[3,9,11]; s=[i for i in range(12) if i not in t]
for i in np.argsort(m):
    print(i,round(m[i],4),round(b[i],4),int(np.argmax(Bc[:,i])),round(Bc[:,i].max(),3),
          round(Bc[:,i].min(),3),round(Bc[t,i].mean(),3),round(Bc[s,i].mean(),3))
print("Trunk final parameter summaries")
for k in ["conv5_w","conv5_b","conv6_w","conv6_b"]:
    x=D[k]
    print(k, "mean/std",x.mean(),x.std(),"quantiles",np.quantile(x,[0,.05,.25,.5,.75,.95,1]))
