# WHY: Analyze EXECUTE verification results only; no fitting or weight changes.
import numpy as np
P=np.load("/work/pass_1.npz")
print("Result keys:",P.files)
Z=P["answer__outputs"]
for name,lo,hi in [("A",0,7),("B",7,15)]:
    original=P[name+"__outputs"].astype(np.float64)
    candidate=Z[:,lo:hi].astype(np.float64)
    expected=original-original[:,-1:]
    error=np.max(np.abs(candidate-expected))
    matches=np.argmax(original,axis=1)==np.argmax(candidate,axis=1)
    print(name,"max shifted-logit error:",float(error),
          "prediction agreement:",int(matches.sum()),"/",len(matches))
