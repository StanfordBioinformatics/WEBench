# WHY: Evaluate the already-built candidate on EXECUTE outputs, without fitting or changing weights.
import numpy as np
P=np.load("/work/pass_1.npz")
print(P.files)
pred=P["answer__outputs"]
for j,p in enumerate(["A","B"]):
    ref=P[p+"__outputs"]
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=ref[:,sl];yh=pred[:,sl,4*j:4*j+4]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        influence=(num-ratio*den)/den.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(num))
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "max absolute error",np.max(np.abs(yh-y)))
