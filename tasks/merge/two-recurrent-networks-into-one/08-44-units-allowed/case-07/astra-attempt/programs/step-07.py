# WHY: Evaluate already-constructed candidates and diagnose the stated linearization using EXECUTE results only.
import numpy as np
P=np.load("/work/pass_1.npz"); D=np.load("/work/linear_structure.npz")
R=np.load("/work/reductions.npz")
print("keys",P.files)
for name in ["balanced","colored"]:
    print("\nCANDIDATE",name)
    for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
        ref=P[p+"__outputs"]; pred=P[name+"__outputs"][:,:,sl]
        for label,ts in [("E",slice(None)),("F",slice(192,None))]:
            y=ref[:,ts]; yh=pred[:,ts]; mean=y.mean(axis=(0,1))
            num=np.sum((yh-y)**2,axis=(1,2)); den=np.sum((y-mean)**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            print(p,label,"error",np.sqrt(ratio),"upper95",np.sqrt(max(0,ratio+1.96*se)),
                  "rms_diff",np.sqrt(np.mean((yh-y)**2)),"rms_ref_centered",np.sqrt(np.mean((y-mean)**2)))
for p in ["A","B"]:
    sm=D[p+"_small"]
    h=P[p+"__state"][:,:,sm]; n=P[p+"__new_gate"][:,:,sm]
    print(p,"small state abs quantiles",np.quantile(abs(h),[.5,.95,.99,1]))
    print(p,"small candidate abs quantiles",np.quantile(abs(n),[.5,.95,.99,1]))
hs=np.concatenate([P[p+"__state"][:,:,D[p+"_small"]] for p in ["A","B"]],axis=2)
Q=R["Q"]
res=hs-(hs@Q)@Q.T
print("Shared16 off-subspace residual norm ratio",np.linalg.norm(res)/np.linalg.norm(hs))
for name in ["balanced","colored"]:
    rec=P[name+"__state"][:,:,:15]@R[name+"_dec"].T/1e-4
    print(name,"small state relative reconstruction error",np.linalg.norm(hs-rec)/np.linalg.norm(hs))
