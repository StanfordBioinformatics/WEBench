# WHY: Identify structural redundancy and invariant unit groups from weights alone.
import numpy as np
S=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    print("\n",p)
    print("input nonzeros per unit by gate:\n",np.count_nonzero(I,axis=2))
    print("recurrent nonzeros per row by gate:\n",np.count_nonzero(R,axis=2))
    print("recurrent column norms:\n",np.linalg.norm(R,axis=(0,1)))
    print("input row norms:\n",np.linalg.norm(I,axis=2))
    print("biases ih\n",bi,"\nhh\n",bh)
    for g in range(3):
        print("gate",g,"input rank",np.linalg.matrix_rank(I[g]),"rec singular values",np.linalg.svd(R[g],compute_uv=False))
    F=np.concatenate([I.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    D=np.linalg.norm(F[:,None]-F[None,:],axis=2)
    np.fill_diagonal(D,np.inf)
    print("nearest direct local signatures:",[(i,int(np.argmin(D[i])),round(float(np.min(D[i])),5)) for i in range(64)])
