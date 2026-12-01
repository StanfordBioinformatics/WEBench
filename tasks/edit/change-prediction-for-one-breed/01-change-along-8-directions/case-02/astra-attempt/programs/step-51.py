# WHY: Summarize only EXECUTE outputs and verify the frozen artifact; do not run a network.
import numpy as np
import hashlib
from pathlib import Path

m=np.load("/work/measurements.npz")
original_source=m["y"].argmax(1)
original_edit=np.concatenate([
    np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (31,32,33)
]).argmax(1)

def report(name,source,edited,index):
    target=(index<4)&(source==3)
    close=(index>=4)&(index<12)
    unrelated=index>=12
    print(name)
    for title,mask,success in [
        ("eligible target",target,edited==2),
        ("close retention",close,edited==source),
        ("unrelated retention",unrelated,edited==source)
    ]:
        print(title,int(np.sum(mask&success)),"/",int(mask.sum()))
    changed=np.flatnonzero(edited!=source)
    print("Changed example indices:",index[changed].tolist())

report("Original photographs",original_source,original_edit,np.arange(36))
ps=[np.load(f"/work/pass_{i}.npz") for i in range(34,43)]
source=np.concatenate([p["source__outputs"] for p in ps]).argmax(1)
edited=np.concatenate([p["answer__outputs"] for p in ps]).argmax(1)
report("Horizontal flips",source[:36],edited[:36],np.arange(36))
report("Diagonal shifts",source[36:],edited[36:],np.arange(36))

path=Path("/work/answer.npz")
digest=hashlib.sha256(path.read_bytes()).hexdigest()
assert digest==Path("/work/frozen_hash.txt").read_text().strip()
a=np.load(path)
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,8) and a["V"].shape==(8,129)
assert a["U"].dtype==np.float64 and a["V"].dtype==np.float64
assert all(np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e6 for k in a.files)
print("Frozen hash verified:",digest)
print("Rank:",np.linalg.matrix_rank(a["U"]@a["V"]))
