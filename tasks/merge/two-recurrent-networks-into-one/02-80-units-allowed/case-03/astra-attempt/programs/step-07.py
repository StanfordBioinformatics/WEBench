# WHY: Analyze EXECUTE results for the already-fixed candidate, without fitting or modifying weights.
import numpy as np
p=dict(np.load("/work/pass_1.npz"))
print("saved keys",list(p))
for name,off in [("A",0),("B",4)]:
    ref=p[name+"__outputs"]
    pred=p["answer__outputs"][:,:,off:off+4]
    for label,sl in [("all",slice(None)),("final quarter",slice(192,None))]:
        y=ref[:,sl,:]; yh=pred[:,sl,:]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(name,label,"NRMSE",np.sqrt(ratio),
              "approx 95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "max_abs_error",np.max(np.abs(yh-y)))
d=dict(np.load("/work/linear_analysis.npz"))
T=np.load("/work/common_subspace.npz")["T"]
ha=p["A__state"][:,:,d["A_lin"]]
hb=p["B__state"][:,:,d["B_lin"]]
err=ha@T.T-hb
print("A merged state discrepancy:",np.max(np.abs(p["answer__state"][:,:,:64]-p["A__state"])))
print("A/B linear-state max absolute",np.max(np.abs(ha)),np.max(np.abs(hb)))
print("B reconstructed linear state RMS/max error",np.sqrt(np.mean(err**2)),np.max(np.abs(err)))
