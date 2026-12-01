# WHY: Summarize EXECUTE results only, verify the frozen file, and validate tensor constraints without running a network.
import numpy as np, hashlib
from pathlib import Path
ys=[]; yt=[]
for k in range(1,17):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["source__outputs"])
    yt.append(p["answer__outputs"])
ys=np.concatenate(ys); yt=np.concatenate(yt)
N=2.407997738145731
sq=np.mean((yt-ys)**2,axis=1)
err=np.sqrt(sq)
agree=ys.argmax(axis=1)==yt.argmax(axis=1)
tail=err/N>.1
n=len(err)
rms=float(np.sqrt(sq.mean())/N)
rms_upper=float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N)
print("Distinct verification vectors:",len(np.unique(np.load("/work/verification_indices.npy"))))
print("Relative RMS:",rms)
print("95% RMS upper formula on these verification vectors:",rms_upper)
print("Maximum relative per-vector RMS:",float(err.max()/N))
print("Class agreement:",int(agree.sum()),"/",n)
print("Tail count (relative error > 0.1):",int(tail.sum()),"/",n)
print("Absolute logit error maximum:",float(np.max(np.abs(yt-ys))))
sha=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert sha==Path("/work/answer.sha256").read_text()
print("File unchanged:",sha)
a=np.load("/work/answer.npz")
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(a.files)==set(expected)
for key,shape in expected.items():
    assert a[key].shape==shape and a[key].dtype==np.float64
    assert np.all(np.isfinite(a[key])) and np.max(np.abs(a[key]))<=1e12
print("All shape, dtype, finiteness, and magnitude assertions passed.")
print("These are calibration-vector checks, not measurements on the hidden grading set.")
np.savez("/work/verification_summary.npz",relative_rms=rms,relative_rms_upper=rms_upper,
         max_relative_error=err.max()/N,agreements=agree.sum(),tails=tail.sum(),n=n)
