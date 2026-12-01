# WHY: Analyze only saved EXECUTE outputs; do not evaluate networks or adjust weights.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Saved output keys:",r.files)
merged=r["answer__outputs"]
for s,lo,hi in [("A",0,8),("B",8,17)]:
    source=np.asarray(r[s+"__outputs"],dtype=np.float64)
    candidate=np.asarray(merged[:,lo:hi],dtype=np.float64)
    agreement=np.argmax(source,axis=1)==np.argmax(candidate,axis=1)
    difference=candidate-source
    residual=difference-difference.mean(axis=1,keepdims=True)
    print(s, "prediction agreement:",int(agreement.sum()),"/",len(agreement),
          "maximum error after removing common offsets:",float(np.abs(residual).max()))
