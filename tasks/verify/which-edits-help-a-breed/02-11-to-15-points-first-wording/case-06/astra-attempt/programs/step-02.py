# WHY: Inspect output-weight edits and their margin directions; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
print("fc2 norms", np.round(np.linalg.norm(F, axis=1), 4))
print("fc2 biases", np.round(W["fc2_b"], 4))
cs = [14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    d = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    margins = D[c][None,:] - np.delete(D,c,axis=0)
    print(j,c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),3))
    print("margin-direction range",d.min(),d.max(),"mean",d.mean(),
          "positive fraction",np.mean(d>0),
          "all-pair positive fraction",np.mean(margins>0),
          "alignment",np.dot(d,F[c]-np.mean(np.delete(F,c,axis=0),axis=0)))
