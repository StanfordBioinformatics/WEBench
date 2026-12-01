# WHY: Compare regularized least-squares alignments between weight tensors.
# All right-hand sides are weight-derived directions; no input is evaluated.
import numpy as np
from scipy.linalg import eigh
A=np.load("/work/weights_copy.npz")
M={}
for l in [1,2,3,5,6]:
    M[l]=A[f"conv{l}_w"].sum((2,3))
M[4]=np.eye(96)
for g in range(4):
    M[4][g*24:(g+1)*24,g*24:(g+1)*24]+=A["conv4_w"][g*24:(g+1)*24].sum((2,3))
H=A["fc2_w"]-A["fc2_w"].mean(0)
for rect in [False,True]:
    D=(np.maximum(H,0) if rect else H)@A["fc1_w"]
    if rect: D=np.maximum(D,0)
    C=D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1))
    print("fc1-composed cosine, rect",rect)
    print(np.round(C,2))
    for u in range(12):
        print(u,np.argsort(C[u])[-5:-1][::-1].tolist())

save={}
for ridge in [0.01,0.1,1,10]:
    for rect in [False,True]:
        R=H.copy()
        for B in [A["fc1_w"],M[6],M[5],M[4],M[3],M[2],M[1]]:
            if rect: R=np.maximum(R,0)
            G=B@B.T
            lam=ridge*np.trace(G)/len(G)
            R=np.linalg.solve(G+lam*np.eye(len(G)),R.T).T@B
        save[f"r{ridge}_p{rect}"]=R
        print("RIDGE",ridge,"RECT",rect)
        print(np.round(R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12),3))
        print("luminance order",np.argsort(R.sum(1)).tolist())
np.savez("/work/inverse_color.npz",**save)
