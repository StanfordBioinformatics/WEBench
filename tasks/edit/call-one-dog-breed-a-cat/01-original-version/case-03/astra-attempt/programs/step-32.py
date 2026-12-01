# WHY: Summarize existing EXECUTE results and verify the fixed artifact; no network is run or fitted.
import numpy as np, json, hashlib
parts_s=[]; parts_e=[]
for k in range(1,26):
    p=np.load(f"/work/pass_{k}.npz")
    if k==1:
        print("saved result keys:",p.files)
    parts_s.append(np.asarray(p["source__outputs"]).reshape(-1,2))
    parts_e.append(np.asarray(p["answer__outputs"]).reshape(-1,2))
s=np.concatenate(parts_s); e=np.concatenate(parts_e)
ys=s.argmax(axis=1); ye=e.argmax(axis=1)
changed=np.flatnonzero(ys!=ye)
print("samples",len(s),"finite outputs",bool(np.isfinite(s).all() and np.isfinite(e).all()))
print("source prediction counts cat,dog",np.bincount(ys,minlength=2).tolist())
print("edited prediction counts cat,dog",np.bincount(ye,minlength=2).tolist())
print("prediction agreement",int((ys==ye).sum()),"/",len(s))
print("changed prediction indices",changed.tolist())
print("changed logit-pair indices",np.flatnonzero(np.any(s!=e,axis=1)).tolist())
print("source-cat predictions preserved",int(((ys==0)&(ye==0)).sum()),"/",int((ys==0).sum()))
for i in changed:
    print("changed",int(i),"source",s[i].tolist(),"edited",e[i].tolist())
meta=json.load(open("/work/design.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("artifact unchanged:",digest==meta["sha256"])
a=np.load("/work/answer.npz")
print("submission",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
assert digest==meta["sha256"]
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,4) and a["V"].shape==(129,4)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() for k in a.files)
