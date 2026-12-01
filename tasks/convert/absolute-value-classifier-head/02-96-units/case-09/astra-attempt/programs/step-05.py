# WHY: Analyze only EXECUTE-returned outputs and prepare disjoint supplied inputs; do not alter or evaluate weights.
import numpy as np, hashlib
from pathlib import Path
p=np.load("/work/pass_1.npz")
print("EXECUTE result keys:",p.files)
for k in p.files:
    print(k,p[k].shape,p[k].dtype)
keys=p.files
sk=next(k for k in keys if "source" in k and "outputs" in k)
tk=next(k for k in keys if "answer" in k and "outputs" in k)
ys,yt=p[sk],p[tk]
err=np.sqrt(np.mean((yt-ys)**2,axis=1))
N=2.407997738145731
print("Pass 1 relative RMS:",np.sqrt(np.mean(err**2))/N)
print("Pass 1 max relative vector error:",err.max()/N)
print("Pass 1 class agreements:",int(np.sum(ys.argmax(axis=1)==yt.argmax(axis=1))),len(err))
first=np.arange(0,512,64)
remaining=np.setdiff1d(np.arange(512),first)
rng=np.random.default_rng(812896)
chosen=rng.permutation(remaining)[:120]
cal=np.asarray(W["calibration"])
for k,idx in enumerate(chosen.reshape(15,8),start=1):
    np.save(f"/work/probe_{k:02d}.npy",cal[idx].copy())
np.save("/work/verification_indices.npy",np.concatenate([first,chosen]))
sha=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/answer.sha256").write_text(sha)
print("Frozen answer SHA256:",sha)
print("Prepared probes 01 through 15, for 128 distinct verification inputs in total.")
