# WHY: Analyse the frozen-candidate smoke test only; do not modify or select weights.
import numpy as np,hashlib
D=np.load("/work/pass_1.npz")
print("Saved result keys",D.files)
for key in D.files:
    a=D[key]
    print(key,"shape",a.shape,"finite",bool(np.isfinite(a).all()),
          "range",(float(a.min()),float(a.max())))
s=D["source__outputs"]; c=D["answer__outputs"]
print("Source argmaxes",np.argmax(s,axis=1))
print("Candidate argmaxes",np.argmax(c,axis=1))
print("Procedural-input prediction agreement",int(np.sum(s.argmax(1)==c.argmax(1))),"of",len(s))
print("Logit RMS difference",float(np.sqrt(np.mean((s-c)**2))))
print("Logit RMS difference after per-input class centring",
      float(np.sqrt(np.mean(((s-s.mean(1,keepdims=True))-(c-c.mean(1,keepdims=True)))**2))))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==open("/work/frozen_sha256.txt").read()
print("Frozen candidate unchanged",sha)
