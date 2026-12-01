# WHY: Report diagnostics from EXECUTE without fitting, selecting, or changing any weights.
import numpy as np,hashlib
d=np.load("/work/pass_1.npz")
print("saved result keys",d.files)
s=d["source__outputs"]; a=d["answer__outputs"]
hs=d["source__fc1"]; ha=d["answer__fc1"]
print("all returned values finite",all(np.isfinite(d[k]).all() for k in d.files))
print("synthetic predictions source",np.argmax(s,axis=1))
print("synthetic predictions compressed",np.argmax(a,axis=1))
print("synthetic prediction agreement",int(np.sum(np.argmax(s,axis=1)==np.argmax(a,axis=1))),"/",len(s))
sc=s-s.mean(1,keepdims=True); ac=a-a.mean(1,keepdims=True)
print("relative centered-logit difference",float(np.linalg.norm(ac-sc)/np.linalg.norm(sc)))
print("relative fc1 difference",float(np.linalg.norm(ha-hs)/np.linalg.norm(hs)))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("submission unchanged",digest==open("/work/final_sha256.txt").read().strip())
