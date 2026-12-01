# WHY: Inspect the supplied weights and class-head geometry for evidence of label mixing.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 biases",b)
print("fc2 norms",np.linalg.norm(F,axis=1))
Fc=F-F.mean(axis=0)
print("fc2 centered cosine")
print((Fc@Fc.T)/np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)))
print("fc1 biases",W["fc1_b"])
