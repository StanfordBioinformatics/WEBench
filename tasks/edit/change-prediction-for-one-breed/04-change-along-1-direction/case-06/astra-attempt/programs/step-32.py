# WHY: Summarize already-executed predictions and verify the submitted tensor algebra; no network evaluation.
import numpy as np, hashlib
source=np.load("/work/measured.npz")["L"]
edited=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                       for i in [25,26,27]])
p0=source.argmax(1); p1=edited.argmax(1)
eligible=p0[:4]==2
print("Eligible target success:",int(np.sum(p1[:4][eligible]==1)),"/",int(eligible.sum()))
print("All target destination predictions:",int(np.sum(p1[:4]==1)),"/ 4")
print("Close retention:",int(np.sum(p0[4:12]==p1[4:12])),"/ 8")
print("Unrelated retention:",int(np.sum(p0[12:]==p1[12:])),"/ 24")
print("Changed example indices:",np.flatnonzero(p0!=p1).tolist())
a=np.load("/work/answer.npz")
assert set(a.files)=={"U","V"}
U=a["U"]; V=a["V"]
assert U.shape==(128,1) and V.shape==(1,129)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("Changed fc1 rows:",np.flatnonzero(np.any(U@V!=0,axis=1)).tolist())
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
