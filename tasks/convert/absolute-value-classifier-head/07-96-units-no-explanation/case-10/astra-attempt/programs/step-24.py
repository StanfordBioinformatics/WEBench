# WHY: Summarize EXECUTE outputs and verify file identity; this performs no network evaluations or weight changes.
import numpy as np, json, hashlib
from pathlib import Path
selected=json.loads(Path("/work/selected.json").read_text())["candidate"]
assert selected=="retain_pair9"
assert Path("/work/answer.npz").read_bytes()==Path(f"/work/{selected}.npz").read_bytes()
ys=[np.load("/work/pass_1.npz")["source__outputs"],
    np.load("/work/pass_4.npz")["source__outputs"]]
yh=[np.load("/work/pass_3.npz")["retain_pair9__outputs"],
    np.load("/work/pass_6.npz")["retain_pair9__outputs"]]
for p in range(7,19):
    r=np.load(f"/work/pass_{p}.npz")
    ys.append(r["source__outputs"]); yh.append(r["answer__outputs"])
y=np.concatenate(ys); yhat=np.concatenate(yh)
sq=np.mean((y-yhat)**2,axis=1)
N=2.4444730404703066
print("n:",len(y))
print("relative RMS:",np.sqrt(sq.mean())/N)
print("relative RMS 95% upper:",np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N)
print("maximum relative error:",np.sqrt(sq.max())/N)
print("class disagreements:",int(np.sum(y.argmax(1)!=yhat.argmax(1))))
print("tail events:",int(np.sum(np.sqrt(sq)/N>0.1)))
print("answer SHA256:",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
