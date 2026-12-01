# WHY: Analyze only outputs and states already returned by EXECUTE; measure errors without fitting or changing weights.
import numpy as np
P=np.load("/work/pass_1.npz"); D=np.load("/work/structure.npz")
print("saved keys",P.files)
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    y=P[p+"__outputs"]; yh=P["linear_merge__outputs"][:,:,sl]
    for name,t in [("E",slice(None)),("F",slice(192,256))]:
        a=y[:,t]; b=yh[:,t]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"estimate",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "max_abs",np.max(np.abs(a-b)))
    h=P[p+"__state"][:,:,D[p+"_lin"]]
    print(p,"constant-gate state max",np.max(np.abs(h)),
          "RMS",np.sqrt(np.mean(h*h)))
