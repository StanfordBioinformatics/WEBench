# WHY: Measure errors using only EXECUTE-returned outputs and states.
import numpy as np
P=np.load("/work/pass_1.npz"); S=np.load("/work/structure.npz"); J=np.load("/work/joint.npz")
print(P.files)
for p,oy,qstart in (("A",0,0),("B",4,49)):
    for label,sl in (("all",slice(None)),("final quarter",slice(192,None))):
        y=P[p+"__outputs"][:,sl]
        yh=P["shared15__outputs"][:,sl,oy:oy+4]
        n=np.sum((y-yh)**2,axis=(1,2))
        d=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std(n-ratio*d,ddof=1)/np.sqrt(len(n))/d.mean()
        print(p,label,"NRMSE",np.sqrt(ratio),"upper95",np.sqrt(max(0,ratio+1.96*se)),
              "per-sequence",np.sqrt(n/d))
    lin=S[p+"_lin"]
    h=P[p+"__state"][:,:,lin]
    hr=P["shared15__state"][:,:,:15] @ (J["Q"][qstart:qstart+len(lin),:15].T/.01)
    print(p,"linear-state rms/max",np.sqrt(np.mean(h*h)),np.max(np.abs(h)),
          "linear-state difference RMS/max",np.sqrt(np.mean((h-hr)**2)),np.max(np.abs(h-hr)))
