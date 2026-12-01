# WHY: Evaluate the already-built candidate using EXECUTE results only; no fitting or weight changes.
import numpy as np
P=np.load("/work/pass_1.npz")
print("saved keys",P.files)
L=np.load("/work/linear_analysis.npz")
M=np.load("/work/merge_design.npz")
off=15
lo=0
for k,s in enumerate(("A","B")):
    truth=P[s+"__outputs"]; pred=P["answer__outputs"][:,:,4*k:4*k+4]
    for name,start in (("E",0),("F",192)):
        y=truth[:,start:]; yh=pred[:,start:]
        mu=y.mean(axis=(0,1))
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(s,name,"NRMSE",np.sqrt(ratio),"95% upper",upper,
              "per-sequence",np.sqrt(num/den))
    h=P[s+"__state"]
    idx=L[s+"_L"]; non=L[s+"_N"]
    reconstruction=P["answer__state"][:,:,:15]@M["Q"][lo:lo+len(idx)].T/float(M["scale"])
    print(s,"linear block maximum absolute state",np.max(np.abs(h[:,:,idx])))
    print(s,"linear-state reconstruction max/rms error",np.max(np.abs(reconstruction-h[:,:,idx])),
          np.sqrt(np.mean((reconstruction-h[:,:,idx])**2)))
    print(s,"nonlinear-state max/rms error",np.max(np.abs(P["answer__state"][:,:,off:off+len(non)]-h[:,:,non])),
          np.sqrt(np.mean((P["answer__state"][:,:,off:off+len(non)]-h[:,:,non])**2)))
    lo+=len(idx); off+=len(non)
