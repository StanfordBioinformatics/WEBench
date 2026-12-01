# WHY: Compute validation metrics from EXECUTE outputs and verify submission identity; no fitting.
import numpy as np
passes=[np.load(f"/work/pass_{k}.npz") for k in range(1,5)]
metrics={}
for p,j in [("A",0),("B",4)]:
    y=np.concatenate([a[p+"__outputs"] for a in passes])
    yh=np.concatenate([a["shared_linear__outputs"][:,:,j:j+4] for a in passes])
    for label,sl in [("E",slice(None)),("F",slice(192,256))]:
        a=y[:,sl]; ah=yh[:,sl]
        num=np.sum((a-ah)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        metrics[label+"_"+p]=[float(np.sqrt(ratio)),float(upper)]
        print(label+"_"+p,"estimate",np.sqrt(ratio),"upper95",upper,
              "worst per-sequence ratio",np.sqrt(np.max(num/den)))
A=np.load("/work/answer.npz"); C=np.load("/work/shared_linear.npz")
print("Answer identical to tested candidate:",all(np.array_equal(A[k],C[k]) for k in A.files))
print("Parameters:",sum(a.size for a in A.values()))
print("All float64/finite:",all(a.dtype==np.float64 and np.all(np.isfinite(a)) for a in A.values()))
np.savez("/work/validation_metrics.npz",**{k:np.array(v) for k,v in metrics.items()},n_sequences=np.array(20))
