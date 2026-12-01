# WHY: Analyze the completed smoke test without modifying or selecting weights, and verify the frozen artifact.
import numpy as np
import hashlib
P=np.load("/work/pass_1.npz")
print("saved keys",P.files)
for key in P.files:
    a=P[key]
    print(key,a.shape,"finite",bool(np.isfinite(a).all()),"range",float(a.min()),float(a.max()))
s=P["source__outputs"]
a=P["answer__outputs"]
sc=s-s.mean(axis=1,keepdims=True)
ac=a-a.mean(axis=1,keepdims=True)
cos=np.sum(sc*ac,axis=1)/(np.linalg.norm(sc,axis=1)*np.linalg.norm(ac,axis=1)+1e-30)
print("source predictions",np.argmax(s,axis=1))
print("candidate predictions",np.argmax(a,axis=1))
print("top-1 agreement",int(np.sum(np.argmax(s,axis=1)==np.argmax(a,axis=1))),"/",len(s))
print("centered logit cosine per input",cos)
print("logit RMSE",float(np.sqrt(np.mean((a-s)**2))))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read().strip()
print("frozen artifact unchanged",digest)
