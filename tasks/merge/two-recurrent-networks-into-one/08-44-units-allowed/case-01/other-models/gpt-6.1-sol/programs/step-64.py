# WHY: Compute confirmation and pooled error confidence intervals from saved EXECUTE results, and audit the final file.
import numpy as np, hashlib
def source_range(start,end):
    return {p:np.concatenate([np.load(f"/work/pass_{i}.npz")[p+"__outputs"] for i in range(start,end)]) for p in ["A","B"]}
Yold=source_range(3,15)
Ynew=source_range(33,45)
Hold=np.concatenate([np.load(f"/work/pass_{i}.npz")["candidate_strict__outputs"] for i in range(21,33)])
Hnew=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(45,51)])
results={}
for label,Y,H in [
    ("confirmation",Ynew,Hnew),
    ("pooled",{p:np.concatenate([Yold[p],Ynew[p]]) for p in ["A","B"]},np.concatenate([Hold,Hnew]))]:
    print("\n"+label, "n =",len(H),"all outputs finite:",np.isfinite(H).all())
    for ip,p in enumerate(["A","B"]):
        for lo,g in [(0,"E"),(192,"F")]:
            y=Y[p][:,lo:]; est=H[:,lo:,4*ip:4*ip+4]
            nums=np.sum((est-y)**2,axis=(1,2))
            dens=np.sum((y-y.mean((0,1)))**2,axis=(1,2))
            ratio=nums.mean()/dens.mean()
            se=np.std(nums-ratio*dens,ddof=1)/(np.sqrt(len(nums))*dens.mean())
            upper=np.sqrt(max(0,ratio+1.959963984540054*se))
            print(f"{g}_{p}: estimate {np.sqrt(ratio):.6f}, upper95 {upper:.6f}")
            results[f"{label}_{g}_{p}"]=np.array([np.sqrt(ratio),upper])
np.savez("/work/final_metrics.npz",**results)
A=np.load("/work/answer.npz"); B=np.load("/work/candidate_strict.npz")
assert set(A.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in A.files:
    assert np.array_equal(A[k],B[k])
    assert A[k].dtype==np.float64 and np.isfinite(A[k]).all()
    assert np.max(abs(A[k]))<=1e8
print("\nFinal file is identical to original gate-preserving candidate.")
print("Parameter count",sum(A[k].size for k in A.files))
print("Max parameter magnitude",max(np.max(abs(A[k])) for k in A.files))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
