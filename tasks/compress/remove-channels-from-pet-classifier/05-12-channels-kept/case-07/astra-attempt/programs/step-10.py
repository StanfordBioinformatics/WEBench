# WHY: Analyze the completed sanity pass without changing or selecting weights.
import numpy as np
P=np.load("/work/pass_1.npz")
print("saved arrays",P.files)
for name in P.files:
    a=P[name]
    print(name,"shape",a.shape,"finite",bool(np.all(np.isfinite(a))),
          "range",float(np.min(a)),float(np.max(a)))
s=P["source__outputs"]
c=P["answer__outputs"]
print("synthetic argmax agreement",int(np.sum(np.argmax(s,1)==np.argmax(c,1))),"of",len(s))
print("source predictions",np.argmax(s,1))
print("candidate predictions",np.argmax(c,1))
print("synthetic logit RMS difference",float(np.sqrt(np.mean((s-c)**2))))
print("No natural-photo accuracy was measured; no weights were changed from these results.")
