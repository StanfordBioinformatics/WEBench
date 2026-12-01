# WHY: Summarize already-returned EXECUTE results and verify that no post-test weight changes occurred.
import numpy as np, json, hashlib
p=np.load("/work/pass_1.npz")
print("saved result keys",p.files)
s=p["source__outputs"];c=p["answer__outputs"]
assert np.isfinite(s).all() and np.isfinite(c).all()
sp=s.argmax(axis=1);cp=c.argmax(axis=1)
sc=s-s.mean(axis=1,keepdims=True);cc=c-c.mean(axis=1,keepdims=True)
print("source predictions",sp.tolist())
print("candidate predictions",cp.tolist())
print("synthetic top-1 agreement",int(np.sum(sp==cp)),"of",len(sp))
print("logit RMSE",float(np.sqrt(np.mean((s-c)**2))))
print("centered-logit relative Frobenius error",float(np.linalg.norm(sc-cc)/np.linalg.norm(sc)))
audit=json.load(open("/work/final_audit.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==audit["sha256"]
print("answer hash unchanged",digest)
print("No natural-photo accuracy test was performed.")
