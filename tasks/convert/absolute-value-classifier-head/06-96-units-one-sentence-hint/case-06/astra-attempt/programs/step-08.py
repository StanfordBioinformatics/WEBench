# WHY: Analyze only saved EXECUTE outputs, and copy an existing analytic candidate unchanged.
import numpy as np, shutil
N=2.140378189708433
names=["margin11","weighted11","weighted13"]
data=[np.load(f"/work/pass_{i}.npz") for i in (1,2)]
print("Saved result keys:",data[0].files)
for name in names:
    target=np.concatenate([p[f"{name}__outputs"] for p in data])
    source=np.concatenate([p["source__outputs"] for p in data])
    e2=np.mean((target-source)**2,axis=1)
    print(name,"n",len(e2),"relative RMS",np.sqrt(e2.mean())/N,
          "maximum relative per-vector RMS",np.sqrt(e2.max())/N,
          "class agreements",int(np.sum(target.argmax(axis=1)==source.argmax(axis=1))))
shutil.copyfile("/work/weighted13.npz","/work/answer.npz")
print("Copied weighted13.npz to answer.npz; weights unchanged.")
