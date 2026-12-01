# WHY: Summarize EXECUTE-only validation and verify the fixed candidate; no fitting.
import numpy as np
P=np.load("/work/pass_1.npz")
A=np.load("/work/pass_2.npz")["A__outputs"]
B=np.load("/work/pass_3.npz")["B__outputs"]
C=np.load("/work/pass_4.npz")["answer__outputs"]
yh=np.concatenate([P["shared_linear__outputs"],C])
for p,v,sl in (("A",A,slice(0,4)),("B",B,slice(4,8))):
    y=np.concatenate([P[p+"__outputs"],v])
    for start,metric in ((0,"E"),(192,"F")):
        target=y[:,start:]; error=yh[:,start:,sl]-target
        a=np.sum(error**2,axis=(1,2))
        b=np.sum((target-target.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/np.sqrt(len(a))/b.mean()
        print(f"{metric}_{p}: n={len(a)}, NRMSE={np.sqrt(ratio):.8f}, "
              f"95% upper={np.sqrt(ratio+1.96*se):.8f}, "
              f"max sequence NRMSE={np.sqrt(a/b).max():.8f}")
candidate=np.load("/work/answer.npz")
original=np.load("/work/shared_linear.npz")
assert set(candidate.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(candidate[k],original[k]) for k in candidate.files)
assert all(candidate[k].dtype==np.float64 for k in candidate.files)
assert all(np.isfinite(candidate[k]).all() and abs(candidate[k]).max()<=1e8 for k in candidate.files)
print("Weights unchanged; all tensors float64, finite, and within magnitude limits.")
print("Parameter count",sum(candidate[k].size for k in candidate.files))
