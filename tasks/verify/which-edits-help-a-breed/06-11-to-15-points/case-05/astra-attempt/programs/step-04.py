# WHY: Compare edit directions with weight-derived class directions; no inputs or network activations are used.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
dirs=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; dirs.append(d/np.linalg.norm(d))
        print("row",r,"positive-F dots at thresholds -0.05,0,.03,.06,.1:",
              [round(float(d@np.maximum(F[c]-t,0)),6) for t in [-.05,0,.03,.06,.1]])
        print("sum edit on target F bins",
              [(round(float(t),3),int(np.sum((F[c]>=t)&(F[c]<u))),
                round(float(d[(F[c]>=t)&(F[c]<u)].sum()),6),
                round(float(np.linalg.norm(d[(F[c]>=t)&(F[c]<u)])),6))
               for t,u in [(-1,-.1),(-.1,-.05),(-.05,0),(0,.05),(.05,.1),(.1,1)]])
        k=np.argsort(-F[c])[:20]
        print("top class features [idx, class weight, edit]",np.column_stack([k,F[c,k],d[k]]))
print("\nNormalized edit-direction Gram matrix:")
print(np.array(dirs)@np.array(dirs).T)
print("\nfc1 nearest row pairs cosine:")
An=A/np.linalg.norm(A,axis=1,keepdims=True)
C=An@An.T; np.fill_diagonal(C,-np.inf)
ii=np.argsort(C.ravel())[-12:]
for i in ii:
    r,s=np.unravel_index(i,C.shape)
    print(r,s,C[r,s])
