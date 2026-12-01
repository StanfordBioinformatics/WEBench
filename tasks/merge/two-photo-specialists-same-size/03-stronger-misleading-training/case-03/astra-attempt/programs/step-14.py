# WHY: Inspect only weight products and update norms for structural redundancy and task-specific connectivity.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=3,suppress=True,linewidth=170)
V=W["base_conv5_w"].reshape(128,-1)
Q=V@V.T
saved={}
for p in ["A","B"]:
    c=W[p+"_conv6_w"][:,:,:,0]
    deltaF=W[p+"_fc1_w"]-W["base_fc1_w"]
    cn=np.linalg.norm(deltaF,axis=0)
    rn=np.linalg.norm(deltaF,axis=1)
    saved[p+"_fc1_col_delta"]=cn
    print("\n",p,"fc1 column delta norms sorted [index,norm]")
    ix=np.argsort(cn)
    print(np.c_[ix,cn[ix]])
    print("fc1 row delta norms sorted")
    ix=np.argsort(rn)
    print(np.c_[ix,rn[ix]])
    gram=np.einsum("oik,ij,pjk->op",c,Q,c,optimize=True)
    norms=np.sqrt(np.diag(gram))
    cos=gram/np.maximum(norms[:,None]*norms[None,:],1e-30)
    np.fill_diagonal(cos,-1)
    ix=np.argsort(cos.max(1))[-20:]
    print("upstream-composed most similar [index,neighbor,cos]")
    print(np.c_[ix,cos.argmax(1)[ix],cos.max(1)[ix]])
np.savez("/work/connectivity_stats.npz",**saved)
