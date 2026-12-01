# WHY: Check pass 18: the answer file's returned logits must equal (mean of the two returned source breed logits) + (gamma_c - mean gamma) * (mean of returned fc1 activations), and fc1 must match the source's. Also list the decisions next to the source's mixture rule. Analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("/work/pass_18.npz")
Z = d["source__outputs"]; Hs = d["source__fc1"]; A = d["answer__outputs"]; Ha = d["answer__fc1"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
gamma = np.load("/work/design_consts.npz")["gamma"]
print("fc1 answer vs source: max abs diff %.2e" % np.abs(Ha-Hs).max())
mean = np.stack([(Z[:,a]+Z[:,b])/2 for a,b in classes], 1)
expected = mean + np.outer(Hs.mean(1), gamma-gamma.mean())
print("max |answer logits - expected| = %.2e" % np.abs(A-expected).max())
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
print("answer argmax      :", A.argmax(1))
print("mixture-rule argmax:", lse.argmax(1))
print("mean-rule argmax   :", mean.argmax(1))
print("answer logits[0]:", A[0])
