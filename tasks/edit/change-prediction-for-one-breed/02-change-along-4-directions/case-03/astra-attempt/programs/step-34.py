# WHY: Summarize recorded outputs and prepare a fixed robustness check without changing the answer.
import numpy as np, hashlib
D=np.load("/work/measured.npz")
L1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [25,26,27]])
p0=D["L"].argmax(1); p1=L1.argmax(1)
eligible=p0[:4]==2
print("Targets at destination:",np.sum(p1[:4]==1),"/ 4")
print("Source-eligible target successes:",np.sum((p1[:4]==1)&eligible),"/",eligible.sum())
print("Close retained:",np.sum(p1[4:12]==p0[4:12]),"/ 8")
print("Unrelated retained:",np.sum(p1[12:]==p0[12:]),"/ 24")
print("Changed indices:",np.flatnonzero(p0!=p1))
X=np.load("/work/examples.npy")
Y=[]
for x in X:
    y=x[:,:,::-1]
    pad=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
    Y.append(pad[:,6:70,2:66].copy())
Y=np.stack(Y)
for k,lo in enumerate(range(0,36,8)):
    np.save(f"/work/robust_{k}.npy",Y[lo:lo+8])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Frozen answer SHA256:",digest)
