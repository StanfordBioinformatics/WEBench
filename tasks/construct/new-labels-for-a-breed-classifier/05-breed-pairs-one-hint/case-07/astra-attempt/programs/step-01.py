# WHY: Inspect supplied weights only to guide an analytic merge of paired breed rows.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
fb = np.asarray(W["fc1_b"])
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
print("fc2 bias:", b)
print("fc2 row L2:", np.linalg.norm(A,axis=1))
print("fc2 row means:", A.mean(axis=1))
print("fc2 column mean stats:", A.mean(axis=0).min(), A.mean(axis=0).max(), np.linalg.norm(A.mean(axis=0)))
print("fc1 bias range:", fb.min(), fb.max())
print("fc1 row L2 range:", np.linalg.norm(F,axis=1).min(), np.linalg.norm(F,axis=1).max())
print("fc1 column L2 range:", np.linalg.norm(F,axis=0).min(), np.linalg.norm(F,axis=0).max())
Ac = A-A.mean(axis=0)
for i,j in pairs:
    cosine = Ac[i]@Ac[j] / np.linalg.norm(Ac[i]) / np.linalg.norm(Ac[j])
    diff = (Ac[i]-Ac[j])/2
    mean = (Ac[i]+Ac[j])/2
    print("pair",i,j,"cos",round(cosine,4),"mean L2",round(np.linalg.norm(mean),4),
          "half-diff L2",round(np.linalg.norm(diff),4),"max sum",round(np.maximum(Ac[i],Ac[j]).sum(),4),
          "mean biases",round((b[i]+b[j])/2,4))
for name in W:
    x = np.asarray(W[name])
    print(name, x.shape, "mean", float(x.mean()), "sd", float(x.std()), "min", float(x.min()), "max", float(x.max()))
