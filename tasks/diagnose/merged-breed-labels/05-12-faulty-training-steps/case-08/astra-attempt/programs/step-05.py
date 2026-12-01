# WHY: Use weight-only SVD projections to isolate broad fc2 shifts from directions shared with fc1.
import numpy as np
z=np.load("/work/head.npz"); A,b,F,d=[z[k] for k in ["A","b","F","d"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.ones(128)
for mode in ["raw","center_columns","center_rows","double_center"]:
    G=F.copy()
    if mode in ["center_columns","double_center"]: G-=G.mean(0,keepdims=True)
    if mode in ["center_rows","double_center"]: G-=G.mean(1,keepdims=True)
    U,S,V=np.linalg.svd(G,full_matrices=False)
    print("\nMODE",mode)
    for k in [0,3,5,8,10,12,16,20,30,40,60]:
        p=v-U[:,:k]@(U[:,:k].T@v)
        out=A@p/(p@p)
        print("rank",k,"direction norm",round(np.linalg.norm(p),3),"shift",out)
print("\nfc2 centered singular values:")
C=A-A.mean(0,keepdims=True)
U,S,V=np.linalg.svd(C,full_matrices=False)
print(S)
print("fc2 row mean:",A.mean(1))
