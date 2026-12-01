# WHY: Summarize recorded EXECUTE logits descriptively; no network evaluation or behavioral fitting.
import numpy as np
portrait_passes=list(range(1,8))+[12]
def load(n):
    f=np.load(f"/work/pass_{n}.npz")
    if n==1: print("Saved result keys:",f.files)
    return np.asarray(f["source__outputs"])
A=np.stack([load(n) for n in portrait_passes])
C=np.concatenate([load(n) for n in range(8,12)])
print("Portrait argmax counts over all inputs:",np.bincount(A.reshape(-1,16).argmax(1),minlength=16))
print("class, intended-portrait wins/8, mean intended logit, mean intended margin, max margin")
for j in range(16):
    a=A[:,j,:]; other=a.copy(); other[:,j]=-np.inf
    margin=a[:,j]-other.max(1)
    print(j,int((margin>0).sum()),*np.round([a[:,j].mean(),margin.mean(),margin.max()],3))
print("Noise argmax counts:",np.bincount(C.argmax(1),minlength=16))
print("Noise mean logits:",np.round(C.mean(0),2))
print("Noise max logits:",np.round(C.max(0),2))
np.savez("/work/summary_12.npz",portraits=A,controls=C)
