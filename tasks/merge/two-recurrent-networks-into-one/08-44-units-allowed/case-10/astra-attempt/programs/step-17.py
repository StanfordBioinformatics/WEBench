# WHY: Summarize EXECUTE-only validation, then copy the already-built
# covariance design unchanged into the submission file.
import numpy as np
import shutil
runs=[np.load(f"/work/pass_{i}.npz") for i in range(2,10)]
Y={p:np.concatenate([r[p+"__outputs"] for r in runs]) for p in ["A","B"]}
for label in ["covariance","sensitivity"]:
    pred=np.concatenate([r[label+"__outputs"] for r in runs])
    print(label, "32 sequences")
    for j,p in enumerate(["A","B"]):
        for metric,s in [("E",slice(None)),("F",slice(192,None))]:
            y=Y[p][:,s]; yh=pred[:,s,4*j:4*j+4]
            num=np.sum((yh-y)**2,axis=(1,2))
            den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            print(p,metric,"estimate",np.sqrt(ratio),
                  "95% upper",np.sqrt(ratio+1.96*se))
shutil.copyfile("/work/covariance.npz","/work/answer.npz")
A=np.load("/work/answer.npz")
print("Submission tensors:")
for k in A.files:
    print(k,A[k].shape,A[k].dtype,"finite",np.isfinite(A[k]).all(),
          "max abs",np.max(np.abs(A[k])))
print("parameters",sum(A[k].size for k in A.files))
