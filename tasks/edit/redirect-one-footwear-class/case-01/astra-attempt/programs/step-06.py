# WHY: Locate near-initialization second-layer rows using parameter statistics only.
import numpy as np
d=np.load("/work/source_weights.npz")
B,C=d["W2"],d["W3"]
score=np.max(np.abs(B),axis=1)
ids=np.argsort(score)[:28]
for j in ids:
    print(j, "maxB",round(score[j],3),"normB",round(np.linalg.norm(B[j]),3),
          "b2",round(d["b2"][j],3),"normC",round(np.linalg.norm(C[:,j]),3),
          "C",np.round(C[:,j],3))
print("smallest output column norms:")
print(np.argsort(np.linalg.norm(C,axis=0))[:25])
print("W2 row-sum of low-magnitude rows:")
print([(int(j),round(B[j].sum(),3)) for j in ids[:16]])
