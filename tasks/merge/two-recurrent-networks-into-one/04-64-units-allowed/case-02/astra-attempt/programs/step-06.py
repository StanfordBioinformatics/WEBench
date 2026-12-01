# WHY: Analyze EXECUTE pass 1 outputs and states for the already-built candidate; no fitting or network execution.
import numpy as np
R = np.load("/work/pass_1.npz")
J = np.load("/work/joint_linear.npz")
Q = J["U"][:,:16]
print("Stored arrays:",R.files)
for j,p in enumerate(["A","B"]):
    y = R[p+"__outputs"]
    yh = R["answer__outputs"][:,:,4*j:4*j+4]
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        a,b = y[:,sl],yh[:,sl]
        numerator = np.sum((a-b)**2,axis=(1,2))
        denominator = np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio = numerator.mean()/denominator.mean()
        se = np.std(numerator-ratio*denominator,ddof=1)/(np.sqrt(len(a))*denominator.mean())
        print(p,label,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "per-sequence SSE",numerator,"variance",denominator.sum()/a.size)
    D = np.load("/work/structure_"+p+".npz")
    h = R[p+"__state"][:,:,D["lin"]]
    hrec = R["answer__state"][:,:,:16] @ (Q[j*49:(j+1)*49].T/1e-3)
    print(p,"constant-gate state max",np.abs(h).max(),
          "state rms",np.sqrt(np.mean(h*h)),
          "reconstruction rms error",np.sqrt(np.mean((h-hrec)**2)))
