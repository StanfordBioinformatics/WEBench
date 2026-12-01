# WHY: Inspect supplied weight statistics and class-head geometry using weights only.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean",float(a.mean()),"std",float(a.std()))
print("names",np.argmax(W["names_onehot"],axis=1))
print("fc2_b",W["fc2_b"])
F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
print("centered head cosine:\n",np.round(Fc@Fc.T/np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)),3))
print("fc1_b",np.round(W["fc1_b"],3))
