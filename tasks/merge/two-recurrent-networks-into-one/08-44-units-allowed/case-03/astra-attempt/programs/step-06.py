# WHY: Evaluate the fixed candidate using EXECUTE results only; no parameters are chosen or fitted here.
import numpy as np
D=np.load("/work/pass_1.npz"); P=np.load("/work/linear_parts.npz")
print("keys",D.files)
for j,p in enumerate(["A","B"]):
    y=D[p+"__outputs"]; yh=D["linear_shared__outputs"][:,:,4*j:4*j+4]
    for name,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        numer=np.sum((a-b)**2,axis=(1,2))
        denom=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numer.mean()/denom.mean()
        se=np.std(numer-ratio*denom,ddof=1)/np.sqrt(len(a))/denom.mean()
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "per-sequence",np.sqrt(numer/denom))
    h=D[p+"__state"][:,:,P[p+"_l"]]
    n=D[p+"__new_gate"][:,:,P[p+"_l"]]
    print(p,"linear state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,.999,1]))
    print(p,"linear candidate abs quantiles",np.quantile(np.abs(n),[.5,.9,.99,.999,1]))
    print(p,"output mean",y.mean(axis=(0,1)),"std",y.std(axis=(0,1)))
