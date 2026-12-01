# WHY: Compare output weight directions directly and after composition with the head, to look for related classes.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for key in W:
 a=W[key]
 print(key, a.shape, np.min(a), np.max(a), np.sqrt((a*a).mean()))
def sim(x):
 x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
 return x@x.T
A=W["fc2_w"] - W["fc2_w"].mean(axis=0)
B=W["fc1_w"]
print("head sim", sim(A))
print("head product sim", sim(A@B))
print("bias",W["fc2_b"])
print("known",W["known_units"])
