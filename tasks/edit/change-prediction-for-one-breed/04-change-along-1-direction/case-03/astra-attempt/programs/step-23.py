# WHY: Compare saved EXECUTE outputs and validate the submitted tensors; no network is run.
import numpy as np, hashlib
d=np.load("/work/measured.npz")
p0=d["y"].argmax(axis=1)
out=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                    for i in (16,17,18)])
p1=out.argmax(axis=1)
eligible=(np.arange(36)<4)&(p0==2)
print("Supplied targets receiving destination:",np.sum(p1[:4]==1),"/ 4")
print("Eligible supplied target successes:",np.sum(p1[eligible]==1),"/",eligible.sum())
print("Close retention:",np.sum(p1[4:12]==p0[4:12]),"/ 8")
print("Unrelated retention:",np.sum(p1[12:]==p0[12:]),"/ 24")
print("Changed non-target examples:")
for i in np.where((p1!=p0)&(np.arange(36)>=4))[0]:
    print("index",i,"breed",int(d["breed"][i]),"prediction",p0[i],"->",p1[i])
a=np.load("/work/answer.npz")
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,1) and a["V"].shape==(1,129)
for name in a.files:
    x=a[name]
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
print("File SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
