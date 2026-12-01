# WHY: Analyze the allowed EXECUTE result only as a smoke test; do not fit or modify any weights.
import numpy as np,hashlib,json
P=np.load("/work/pass_1.npz")
print("Saved result keys:",P.files)
for name in P.files:
    a=P[name]
    print(name,a.shape,"finite",np.isfinite(a).all(),
          "min/max",float(a.min()),float(a.max()))
s=P["source__outputs"];a=P["answer__outputs"]
print("Synthetic-input top-1 agreement:",int(np.sum(s.argmax(1)==a.argmax(1))),"/",len(s))
print("Synthetic-input logit RMS difference:",float(np.sqrt(np.mean((s-a)**2))))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==json.load(open("/work/design_record.json"))["sha256"]
print("Frozen answer unchanged:",digest)
