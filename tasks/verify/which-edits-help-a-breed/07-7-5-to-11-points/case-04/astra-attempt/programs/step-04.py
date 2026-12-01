# WHY: Compare edits with weight-derived feature-activity proxies and class directions; no network is run.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
Dn=D/np.linalg.norm(D,axis=1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("coordinate | fc1 row sum | b1 | fc2 column norm | normalized target edits")
for i in range(128):
    print(f"{i:3} {B[i].sum():7.3f} {b[i]:7.3f} {np.linalg.norm(A[:,i]):7.3f}",np.round(Dn[:,i],3))
print("\nMask-based target class alignments; cut is minimum fc1 row sum")
for t in [-10,-2,-1.5,-1,-.5,0,.5]:
    m=B.sum(axis=1)>t
    cent=A-A.mean(axis=0)
    print("cut",t,"kept",sum(m),
          "dot",np.round(np.sum(D[:,m]*cent[cs][:,m],axis=1),5),
          "pos dot",np.round(np.sum(D[:,m]*np.maximum(cent[cs][:,m],0),axis=1),5),
          "sum",np.round(D[:,m].sum(axis=1),5))
