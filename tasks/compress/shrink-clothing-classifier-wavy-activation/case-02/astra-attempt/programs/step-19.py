# WHY: Compare the prebuilt candidates using EXECUTE outputs, without fitting.
import numpy as np, json
from scipy.special import softmax
from pathlib import Path
s=np.load("/work/pass_1.npz")
print("saved keys",s.files)
y=s["source__outputs"]
p=softmax(y,axis=-1)
rows=[]
for i in range(2,16):
    f=np.load(f"/work/pass_{i}.npz")
    key=next(k for k in f.files if k.endswith("__outputs"))
    z=f[key]
    tv=.5*np.abs(softmax(z,axis=-1)-p).sum(axis=-1)
    agreement=(z.argmax(axis=-1)==y.argmax(axis=-1))
    centered=(z-y)-(z-y).mean(axis=-1,keepdims=True)
    rows.append({"name":key.removesuffix("__outputs"),"pass":i,"n":len(y),
                 "agreement":float(agreement.mean()),"mean_TV":float(tv.mean()),
                 "TV_se":float(tv.std(ddof=1)/np.sqrt(len(y))),
                 "centered_logit_RMSE":float(np.sqrt(np.mean(centered**2)))})
for r in sorted(rows,key=lambda r:r["mean_TV"]):
    print(r)
Path("/work/comparison_16.json").write_text(json.dumps(rows,indent=2))
