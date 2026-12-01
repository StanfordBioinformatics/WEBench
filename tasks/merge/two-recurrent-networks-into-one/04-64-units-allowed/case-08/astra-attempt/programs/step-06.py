# WHY: Analyze EXECUTE outputs for the already-built candidate and quantify
# how small the source constant-gate states are; no network is run or fitted.
import numpy as np
P=np.load("/work/pass_1.npz"); D=np.load("/work/linear_parts.npz")
print(P.files)
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=P["shared_linear__outputs"][:,:,4*j:4*j+4]
    h=P[p+"__state"][:,:,D[p+"_L"]]
    print("\n",p,"linear-state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,.999,1]))
    print("output std",np.std(y,axis=(0,1)),"max abs error",np.max(np.abs(yh-y)))
    for title,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((b-a)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(title,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "per sequence",np.sqrt(num/den))
