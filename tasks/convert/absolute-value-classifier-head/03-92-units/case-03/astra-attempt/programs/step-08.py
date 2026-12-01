# WHY: Freeze the existing candidate and prepare unchanged calibration inputs for diagnostic EXECUTE passes.
import numpy as np, shutil, hashlib
S=np.load("/work/source_arrays.npz")
rng=np.random.default_rng(2026)
remaining=rng.permutation(np.arange(8,512))[:392]
order=np.concatenate([np.arange(8),remaining])
np.save("/work/validation_indices.npy",order)
for k in range(2,51):
    inds=remaining[(k-2)*8:(k-1)*8]
    np.save(f"/work/eval_{k:02d}.npy",S["calibration"][inds])
shutil.copyfile("/work/keep123.npz","/work/answer.npz")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/locked_answer_sha256.txt","w").write(digest)
print("locked answer SHA256",digest)
print("distinct validation vectors",len(np.unique(order)))
