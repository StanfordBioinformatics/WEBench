# WHY: Analyze parameter quantization and invert weight decay on selected columns; this operates only on weights.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz");B=Z["B"]
cols=[60,107]
src=B[:,cols].astype(np.float32)
factor=np.float32(1-1e-3*5e-4)
old=src.copy()
for _ in range(196):
    old=(old/factor).astype(np.float32)
test=old.copy()
for _ in range(196):
    test=(test*factor).astype(np.float32)
decay_delta=old.astype(np.float64)-src.astype(np.float64)
print("decay reverse-forward error",np.max(np.abs(test-src)))
for j in [1,2,6,8]:
    D=Z[f"D2_{j}"][:,cols]
    a=np.sum(D*decay_delta)/np.sum(decay_delta**2)
    print(j,"fit scale",a,"relative residual",np.linalg.norm(D-a*decay_delta)/np.linalg.norm(D))
    print("ratios delta/inverted-decay",D/decay_delta)
def quant_error(X):
    F=X.astype(np.float32)
    step=np.abs(np.spacing(F)).astype(np.float64)
    return float(np.median(np.abs(X-F.astype(np.float64))/np.maximum(step,1e-40))),float(np.mean(np.abs(X-F.astype(np.float64))/np.maximum(step,1e-40)))
print("\nCandidate fc2 weight quantization errors at proposed inverse-strengths")
for j in [0,1,2,4,5,6,7,8,9]:
    D=Z[f"D2_{j}"][:,:-1]
    print("j",j)
    vals=[]
    for s in [.5,.625,.7,.8,.875,1,1.1428571428571428,1.25,1.4285714285714286,1.5,2,2.5]:
        vals.append((s,*quant_error(B[:,:-1]+s*D)))
    print(vals)
