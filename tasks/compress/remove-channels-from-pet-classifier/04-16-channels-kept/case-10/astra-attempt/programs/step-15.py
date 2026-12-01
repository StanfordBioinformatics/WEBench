# WHY: Analyze the permitted EXECUTE results for reporting only, and verify the frozen candidate has not changed.
import numpy as np, hashlib, json
r=np.load("/work/pass_1.npz")
print("returned arrays",r.files)
for name in r.files:
    a=r[name]
    print(name,"finite",bool(np.all(np.isfinite(a))),"range",(float(a.min()),float(a.max())))
s=r["source__outputs"].astype(np.float64)
c=r["answer__outputs"].astype(np.float64)
sp=np.argmax(s,axis=1); cp=np.argmax(c,axis=1)
print("source predictions",sp)
print("candidate predictions",cp)
print("synthetic prediction agreement",int(np.sum(sp==cp)),"of",len(sp))
sc=s-s.mean(axis=1,keepdims=True)
cc=c-c.mean(axis=1,keepdims=True)
print("centered logit cosine per input",np.sum(sc*cc,axis=1)/(np.linalg.norm(sc,axis=1)*np.linalg.norm(cc,axis=1)))
print("relative centered logit difference",np.linalg.norm(sc-cc)/np.linalg.norm(sc))
manifest=json.load(open("/work/frozen_design.json"))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==manifest["sha256"]
print("frozen submission hash verified",sha)
print("No natural photographs or labels were available; this is not an accuracy or gate test.")
