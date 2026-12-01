# WHY: Compare head weight tensors and their summaries; no network activations or outputs are computed.
import numpy as np
D=np.load("/work/head.npz"); A=D["A"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
stats={"Bmean":B.mean(1),"Bmedian":np.median(B,1),"Bposfrac":(B>0).mean(1),
       "Bnorm":np.linalg.norm(B,axis=1),"Bbias":b,
       "Bq10":np.quantile(B,.1,axis=1),"Bq90":np.quantile(B,.9,axis=1)}
for name,v in stats.items():
    print(name,"quantiles",np.quantile(v,[0,.1,.5,.9,1]))
    print("corr with output rows",np.corrcoef(np.vstack([v,A]))[0,1:])
    X=np.column_stack([np.ones(128),A.T])
    coef=np.linalg.lstsq(X,v,rcond=None)[0]
    print("weight-only linear coefficients",coef[1:],"resid sd",np.std(v-X@coef))
print("fc2 row correlation\n",np.corrcoef(A))
print("fc1 row mean and fc2 column mean correlation",np.corrcoef(B.mean(1),A.mean(0))[0,1])
print("fc1 column mean quantiles",np.quantile(B.mean(0),[0,.1,.5,.9,1]))
print("fc1 weights std",B.std())
