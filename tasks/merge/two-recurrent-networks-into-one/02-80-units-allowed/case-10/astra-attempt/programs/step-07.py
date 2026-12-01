# WHY: Analyze EXECUTE Pass 1 outputs and states; this measures the fixed construction and performs no fitting.
import numpy as np
P=np.load("/work/pass_1.npz"); D=np.load("/work/derived.npz")
print("saved keys:",P.files)
for i,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=P["answer__outputs"][:,:,4*i:4*i+4]
    for label,sl in [("all",slice(None)),("final",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        err=np.sqrt(np.sum((a-b)**2)/np.sum((a-a.mean(axis=(0,1)))**2))
        print(p,label,"normalized error",err,"max abs error",np.max(np.abs(a-b)))
    h=P[p+"__state"][:,:,D[p+"_L"]]
    print(p,"constant-gate state max/rms:",np.max(np.abs(h)),np.sqrt(np.mean(h*h)))
print("A state maximum discrepancy:",np.max(np.abs(P["A__state"]-P["answer__state"][:,:,:64])))
