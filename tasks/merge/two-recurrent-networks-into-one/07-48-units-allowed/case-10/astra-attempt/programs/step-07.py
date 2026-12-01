# WHY: Analyze saved EXECUTE outputs and states; do not fit or change any weights.
import numpy as np
R=np.load("/work/pass_1.npz")
P=np.load("/work/linear_parts.npz")
Q=np.load("/work/shared_linear.npz")["Q"]
print("Saved keys:",R.files)
for k,p in enumerate(["A","B"]):
    y=R[p+"__outputs"]; yh=R["shared45__outputs"][:,:,4*k:4*k+4]
    for label,sl in [("all",slice(None)),("final",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        mean=a.mean(axis=(0,1))
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.sum()/den.sum()
        influence=num-ratio*den
        se=np.std(influence,ddof=1)/np.sqrt(len(num))/np.mean(den)
        print(p,label,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "RMSE",np.sqrt(np.mean((a-b)**2)),"target std",np.sqrt(np.mean((a-mean)**2)),
              "per-sequence",np.sqrt(num/den))
    h=R[p+"__state"][:,:,P[p+"_L"]]
    hn=R[p+"__state"][:,:,P[p+"_N"]]
    hp=R["shared45__state"][:,:,:15]@Q[49*k:49*(k+1)].T/0.01
    nhat=R["shared45__state"][:,:,15+15*k:30+15*k]
    print(p,"linear max state",np.max(np.abs(h)),"linear state RMS error",np.sqrt(np.mean((h-hp)**2)),
          "nonlinear state RMS error",np.sqrt(np.mean((hn-nhat)**2)))
stack=np.concatenate([R[p+"__state"][:,:,P[p+"_L"]] for p in ["A","B"]],axis=-1)
res=stack-(stack@Q)@Q.T
print("Source linear states, off-shared-subspace RMS:",np.sqrt(np.mean(res**2)))
