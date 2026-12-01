# WHY: Compare already-returned EXECUTE logits and confirm the candidate stayed frozen; no fitting or network evaluation.
import numpy as np
import hashlib
files=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
for i,f in enumerate(files,1):
    print("Pass",i,"keys:",f.files)
outputs=[next(f[k] for k in f.files if "outputs" in k) for f in files]
ref,candidate,baseline=outputs
rp=ref.argmax(axis=1)
cp=candidate.argmax(axis=1)
bp=baseline.argmax(axis=1)
print("Source original classes:",rp)
print("Candidate camera classes:",cp)
print("Unchanged-source camera classes:",bp)
print("Candidate agreement:",int(np.sum(rp==cp)),"/",len(rp))
print("Unchanged-source agreement:",int(np.sum(rp==bp)),"/",len(rp))
print("All diagnostic logits finite:",all(np.isfinite(a).all() for a in outputs))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
expected=open("/work/frozen_answer.sha256").read().strip()
assert digest==expected
print("Frozen submission hash verified:",digest)
