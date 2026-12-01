# WHY: Summarize only EXECUTE-returned outputs and verify the frozen submission's structural constraints.
import hashlib
import numpy as np
ALL=np.load("/work/all_measured.npz")
idx=np.load("/work/robust_indices.npy")
p0=ALL["L"][36+idx].argmax(1)
B=ALL["B"][36+idx]
p1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                   for i in range(19,23)]).argmax(1)
target=(B==8)&(p0==2)
close=np.isin(B,[9,10,11])
print("Augmented eligible target success:",int(((p1==3)&target).sum()),"/",int(target.sum()))
print("Augmented close retention:",int(((p1==p0)&close).sum()),"/",int(close.sum()))
print("These views are dependent, not additional independent photographs.")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read()
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,2) and F["V"].shape==(2,129)
for key in F.files:
    assert F[key].dtype==np.float64
    assert np.isfinite(F[key]).all() and np.max(np.abs(F[key]))<=1e6
print("Unchanged SHA256:",digest)
print("Numerical update rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
print("Only modified rows:",np.flatnonzero(np.any(F["U"]@F["V"]!=0,axis=1)).tolist())
