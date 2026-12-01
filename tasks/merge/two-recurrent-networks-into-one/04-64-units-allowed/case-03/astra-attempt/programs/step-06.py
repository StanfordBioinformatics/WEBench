# WHY: Measure the fixed candidate using EXECUTE results; no fitting or network execution.
import numpy as np
d=np.load("/work/pass_1.npz")
print("keys",d.files)
for p,ys,hs in [("A",0,16),("B",4,30)]:
    st=np.load("/work/"+p+"_structure.npz")
    src=d[p+"__outputs"]; pred=d["linear_shared__outputs"][:,:,ys:ys+4]
    for label,sl in [("all",slice(None)),("final",slice(192,None))]:
        y=src[:,sl]; e=pred[:,sl]-y
        den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2)
        print(p,label,"normalized error",np.sqrt(np.sum(e*e)/den),
              "max abs",np.max(np.abs(e)),
              "per-channel RMSE",np.sqrt(np.mean(e*e,axis=(0,1))))
    lin=st["lin"]; non=st["non"]
    h=d[p+"__state"][:,:,lin]
    n=d[p+"__new_gate"][:,:,lin]
    print(p,"constant-gate state rms/max",np.sqrt(np.mean(h*h)),np.max(np.abs(h)),
          "new gate rms/max",np.sqrt(np.mean(n*n)),np.max(np.abs(n)))
    q=np.load("/work/shared16.npz")
    approx=d["linear_shared__state"][:,:,:16]@q["T"+p].T/1e-3
    print(p,"linear-state error rms/max",np.sqrt(np.mean((approx-h)**2)),np.max(np.abs(approx-h)))
    hn=d[p+"__state"][:,:,non]
    pn=d["linear_shared__state"][:,:,hs:hs+14]
    print(p,"nonlinear-state error rms/max",np.sqrt(np.mean((pn-hn)**2)),np.max(np.abs(pn-hn)))
