# WHY: Analyze already-returned EXECUTE arrays; no network execution or weight fitting.
import numpy as np
E=np.load("/work/pass_1.npz"); P=np.load("/work/linear_parts.npz"); S=np.load("/work/shared.npz")
print("keys",E.files)
for j,p in enumerate(["A","B"]):
    y=E[p+"__outputs"]; yh=E["baseline__outputs"][...,4*j:4*j+4]
    for label,sl in [("all",slice(None)),("final",slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]
        numer=np.sum((a-b)**2); denom=np.sum((a-a.mean(axis=(0,1)))**2)
        print(p,label,"NRMSE",np.sqrt(numer/denom),"target rms",np.sqrt(np.mean(a*a)),
              "error max",np.max(np.abs(a-b)))
    h=E[p+"__state"][...,P[p+"_lin"]]
    n=E[p+"__new_gate"][...,P[p+"_lin"]]
    print(p,"small states max/rms",np.max(np.abs(h)),np.sqrt(np.mean(h*h)),
          "candidate max/rms",np.max(np.abs(n)),np.sqrt(np.mean(n*n)))
    print(p,"small candidate cubic bound max",np.max(np.abs(n))**3/3)
h=np.concatenate([E[p+"__state"][...,P[p+"_lin"]] for p in ["A","B"]],axis=-1)
projection=h@S["R"]@S["R"].T
print("off shared-subspace rms",np.sqrt(np.mean((h-projection)**2)),
      "relative",np.linalg.norm(h-projection)/np.linalg.norm(h))
