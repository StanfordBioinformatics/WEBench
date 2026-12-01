# WHY: Summarize the final EXECUTE comparison and copy the chosen, unchanged analytic candidate.
import numpy as np, shutil, hashlib
ids=np.load("/work/fresh_ids.npy")
breeds=np.load("/work/breeds.npy")[ids]
source=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in (45,46)])
p0=source.argmax(1)
for name,passes in (("angular",(47,48)),("residual",(49,50))):
    L=np.concatenate([np.load(f"/work/pass_{i}.npz")[name+"__outputs"] for i in passes])
    p=L.argmax(1)
    target=(breeds==3)&(p0==0)
    close=breeds<3
    unrelated=breeds>=4
    print(name,"fresh eligible target",np.sum(target&(p==2)),"/",target.sum(),
          "close retained",np.sum(close&(p==p0)),"/",close.sum(),
          "unrelated retained",np.sum(unrelated&(p==p0)),"/",unrelated.sum())
shutil.copyfile("/work/angular.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,8) and F["V"].shape==(8,129)
assert all(F[k].dtype==np.float64 and np.isfinite(F[k]).all()
           and np.max(np.abs(F[k]))<=1e6 for k in F.files)
print("Edit rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
print("Maximum entry magnitudes:",{k:float(np.max(np.abs(F[k]))) for k in F.files})
for path in ("/work/angular.npz","/work/answer.npz"):
    print(path,hashlib.sha256(open(path,"rb").read()).hexdigest())
