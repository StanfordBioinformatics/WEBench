# WHY: Cross-check a proposed row-shift mechanism against independent bias and weight statistics.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
t=[3,9,11]; s=[i for i in range(12) if i not in t]
q=B[t].mean(0)-B[s].mean(0)
X=np.column_stack([np.ones(128),q])
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for name,y in [("fc1 row means",A.mean(1)),("fc1 biases",b)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    corrected=y-coef[1]*q
    print(name,"intercept/slope",coef,"correlation",np.corrcoef(y,q)[0,1],
          "residual std",(y-X@coef).std())
    print("corrected mean/std",corrected.mean(),corrected.std(),"quantiles",np.quantile(corrected,[0,.05,.25,.5,.75,.95,1]))
for g in [([0,1,5],11),([2,6,7],3),([4,8,10],9)]:
    qg=B[g[1]]-B[g[0]].mean(0)
    print("group",g,"raw contrast mean/std",qg.mean(),qg.std(),
          "corr with A means",np.corrcoef(qg,A.mean(1))[0,1],
          "corr with b",np.corrcoef(qg,b)[0,1])
print("Bias relation to row means after removing shared contrast")
mr=A.mean(1)-np.linalg.lstsq(X,A.mean(1),rcond=None)[0][1]*q
br=b-np.linalg.lstsq(X,b,rcond=None)[0][1]*q
print("residual correlation",np.corrcoef(mr,br)[0,1])
print("Output bias target/source means",D["fc2_b"][t].mean(),D["fc2_b"][s].mean())
