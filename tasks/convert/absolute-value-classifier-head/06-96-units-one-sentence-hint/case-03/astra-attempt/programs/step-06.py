# WHY: Analyze already returned EXECUTE outputs and prepare fixed validation
# input batches. This code does not run either network or alter the candidate.
import numpy as np
import hashlib
from pathlib import Path
p=np.load("/work/pass_1.npz")
print("pass file keys",p.files)
ys=p["source__outputs"]; yt=p["answer__outputs"]
err=np.sqrt(np.mean((ys-yt)**2,axis=1))
N=2.6455384546558784
print("pass 1 relative RMS",np.sqrt(np.mean(err**2))/N)
print("pass 1 maximum relative vector error",err.max()/N)
print("pass 1 class agreement",np.mean(ys.argmax(axis=1)==yt.argmax(axis=1)))
X=np.asarray(W["calibration"])
for k in range(1,50):
    np.save(f"/work/eval_{8*k:03d}_{8*k+8:03d}.npy",X[8*k:8*k+8].copy())
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/candidate.sha256").write_text(digest+"\n")
print("unchanged candidate SHA256",digest)
print("prepared batches for calibration rows 8 through 399")
