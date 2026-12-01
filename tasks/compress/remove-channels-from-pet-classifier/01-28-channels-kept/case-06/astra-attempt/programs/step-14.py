# WHY: Analyze the completed sanity pass without fitting, selecting, or modifying any weights.
import numpy as np
P=np.load("/work/pass_1.npz")
print("Saved keys",P.files)
for key in P.files:
    a=P[key]
    print(key,a.shape,"finite",np.isfinite(a).all(),
          "range",float(np.min(a)),float(np.max(a)))
s=P["source__outputs"]
c=P["answer__outputs"]
print("Synthetic top-1 agreement",int(np.sum(s.argmax(1)==c.argmax(1))),"/",len(s))
print("Synthetic logits RMSE",float(np.sqrt(np.mean((s-c)**2))))
print("No natural-photo accuracy test was available.")
