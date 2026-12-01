# WHY: Analyze saved EXECUTE results without running networks or fitting weights.
import numpy as np
P=np.load("/work/pass_1.npz")
D=np.load("/work/decomp.npz")
R=np.load("/work/reduction.npz")
print("Keys",P.files)
Y=P["linear_shared__outputs"]
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=Y[:,:,4*j:4*j+4]
    for tag,sl in [("all",slice(None)),("final",slice(192,256))]:
        yy=y[:,sl]; hh=yh[:,sl]
        mean=yy.mean(axis=(0,1),keepdims=True)
        a=np.sum((hh-yy)**2,axis=(1,2)); b=np.sum((yy-mean)**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/np.sqrt(len(a))/b.mean()
        print(p,tag,"NRMSE",np.sqrt(ratio),"upper95",np.sqrt(max(0,ratio+1.96*se)),
              "output std",np.sqrt(b.sum()/yy.size),"max abs error",np.max(abs(hh-yy)))
    lin=D[p+"_lin"]; non=D[p+"_non"]
    h=P[p+"__state"][:,:,lin]; n=P[p+"__new_gate"][:,:,lin]
    reconstructed=P["linear_shared__state"][:,:,:16]@(R["Q"][49*j:49*j+49]/float(R["scale"])).T
    print(p,"reservoir max state",np.max(abs(h)),"max candidate",np.max(abs(n)),
          "reservoir reconstruction relative error",np.linalg.norm(reconstructed-h)/np.linalg.norm(h),
          "max reconstruction error",np.max(abs(reconstructed-h)))
