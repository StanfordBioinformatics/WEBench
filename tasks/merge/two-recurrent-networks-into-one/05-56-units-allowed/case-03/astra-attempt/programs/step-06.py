# WHY: Analyze EXECUTE's saved results; no network is run and no weights are fitted.
import numpy as np
P=np.load("/work/pass_1.npz")
D=np.load("/work/derived.npz")
print("keys",P.files)
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=P["answer__outputs"][:,:,4*j:4*j+4]
    for label,sl in [("all",slice(None)),("final-quarter",slice(192,256))]:
        a=y[:,sl]; e=yh[:,sl]-a
        print(p,label,"normalized error",np.sqrt(np.sum(e*e)/np.sum((a-a.mean(axis=(0,1)))**2)),
              "rmse",np.sqrt(np.mean(e*e)), "max",np.max(abs(e)))
    lin=D[p+"_lin"]
    h=P[p+"__state"][:,:,lin]
    n=P[p+"__new_gate"][:,:,lin]
    print(p,"constant-gate state |h| quantiles",np.quantile(abs(h),[.5,.9,.99,.999,1]))
    print(p,"constant-gate |n| quantiles",np.quantile(abs(n),[.5,.9,.99,.999,1]))
    print(p,"output standard deviations",y.std(axis=(0,1)))
