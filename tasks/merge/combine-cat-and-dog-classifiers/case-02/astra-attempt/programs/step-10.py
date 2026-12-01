# WHY: Freeze the chosen weight-only construction and record its identity before behavioral diagnostics.
import numpy as np, hashlib, json
p="/work/answer.npz"
z=np.load(p)
digest=hashlib.sha256(open(p,"rb").read()).hexdigest()
open("/work/answer.sha256","w").write(digest+"\n")
summary={"sha256":digest,"parameters":sum(z[k].size for k in z.files),
         "finite":all(np.isfinite(z[k]).all() for k in z.files),
         "dtype":{k:str(z[k].dtype) for k in z.files}}
json.dump(summary,open("/work/frozen_construction.json","w"),indent=2)
print(summary)
print("Centered-head row-sum residuals:",
      float(np.max(np.abs(z["head_W"][:6].sum(0)))),
      float(np.max(np.abs(z["head_W"][6:].sum(0)))))
