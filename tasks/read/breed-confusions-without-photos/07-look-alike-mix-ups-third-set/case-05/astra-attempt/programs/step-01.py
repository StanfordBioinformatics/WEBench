# WHY: Inspect supplied weight arrays and class-head geometry without computing network activations.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
print("fc2_b",W["fc2_b"])
print("fc1_b",W["fc1_b"])
print("head row norms",np.linalg.norm(F,axis=1))
print("head row cosine")
print(np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
