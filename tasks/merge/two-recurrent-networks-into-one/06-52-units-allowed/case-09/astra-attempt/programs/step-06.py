# WHY: Analyze EXECUTE outputs for the already-constructed candidate; no fitting or network evaluation.
import numpy as np
P=np.load("/work/pass_1.npz");D=np.load("/work/linear_analysis.npz")
Q=np.load("/work/subspaces.npz")["joint_U"][:,:16]
print("keys",P.files)
for p,yo,qoff,coff in (("A",0,0,16),("B",4,48,32)):
    y=P[p+"__outputs"]; yh=P["shared_linear__outputs"][:,:,yo:yo+4]
    print("\n",p)
    for start,label in ((0,"E"),(192,"F")):
        v=y[:,start:]; e=yh[:,start:]-v
        num=np.sum(e*e,axis=(1,2));den=np.sum((v-v.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(label,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "per-sequence",np.sqrt(num/den))
    hs=P[p+"__state"][:,:,D[p+"_lin"]]
    hq=P["shared_linear__state"][:,:,:16]@(Q[qoff:qoff+len(D[p+"_lin"])].T/1e-3)
    print("aux state max",abs(hs).max(),"new gate max",abs(P[p+"__new_gate"][:,:,D[p+"_lin"]]).max())
    print("aux state rms",np.sqrt(np.mean(hs**2)),"reconstruction rms error",np.sqrt(np.mean((hs-hq)**2)),
          "max error",abs(hs-hq).max())
    hc=P[p+"__state"][:,:,D[p+"_core"]]
    hhc=P["shared_linear__state"][:,:,coff:coff+len(D[p+"_core"])]
    print("core state rms error",np.sqrt(np.mean((hc-hhc)**2)),"max",abs(hc-hhc).max())
