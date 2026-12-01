# WHY: Analyze EXECUTE results for the already-built candidate, without fitting or changing weights.
import numpy as np
P=np.load("/work/pass_1.npz"); B=np.load("/work/linear_blocks.npz")
print("Keys:",P.files)
for p,j in [("A",0),("B",4)]:
    y=P[p+"__outputs"]; yh=P["shared_linear__outputs"][:,:,j:j+4]
    for label,sl in [("all",slice(None)),("final",slice(192,None))]:
        a=y[:,sl]; ah=yh[:,sl]
        num=np.sum((a-ah)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,label,"NRMSE",np.sqrt(ratio),"upper95",np.sqrt(ratio+1.96*se),
              "per-sequence",np.sqrt(num/den))
    h=P[p+"__state"][:,:,B[p+"_lin"]]
    print(p,"linear state abs max",np.max(np.abs(h)),"RMS",np.sqrt(np.mean(h*h)))
    print(p,"output RMS/std",np.sqrt(np.mean(y*y)),np.sqrt(np.mean((y-y.mean(axis=(0,1)))**2)))
