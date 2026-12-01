# WHY: Analyze hidden-unit weight structure and edit alignments, without computing activations for inputs.
import numpy as np
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
D = np.stack([np.asarray(W[f"edit{j}_dw"]) for j in range(10)])
cs = [8,17,3,15,19,14,18,1,16,2]
dead = (F.max(axis=1)<=0)&(b<=0)
linear = (F.min(axis=1)>=0)&(b>=0)
print("fc1 guaranteed dead",np.flatnonzero(dead))
print("fc1 guaranteed linear",np.flatnonzero(linear))
print("fc1 bias min/max",b.min(),b.max())
print("unit: fc1 row norm, bias, sum, min, max, positive count, fc2 col norm, edit col norm")
order = np.argsort(-np.linalg.norm(D,axis=(0,1)))
for k in order:
    print(k, *np.round([np.linalg.norm(F[k]),b[k],F[k].sum(),F[k].min(),F[k].max()],5),
          np.sum(F[k]>0),round(np.linalg.norm(A[:,k]),5),round(np.linalg.norm(D[:,:,k]),5))
print("\nTarget edit algebra:")
for j,c in enumerate(cs):
    d=D[j,c]
    norms=np.linalg.norm(A,axis=1)
    cos=A@d/(norms*np.linalg.norm(d))
    print(j,"norm without guaranteed dead",np.linalg.norm(d[~dead]),
          "dot bias+",d@np.maximum(b,0),
          "dot fc1 row norms",d@np.linalg.norm(F,axis=1),
          "dot fc2 col norms",d@np.linalg.norm(A,axis=0))
    print("cosine with class rows",np.round(cos,3))
