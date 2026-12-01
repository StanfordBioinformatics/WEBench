# WHY: Identify structural unit groups, constant gates, and recurrent block structure from weights.
import numpy as np
S=np.load("/work/sources.npz")
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    V=S[p+"_V"]
    dyn=np.where(np.any(I[:2]!=0,axis=(0,2)) | np.any(R[:2]!=0,axis=(0,2)))[0]
    aux=np.setdiff1d(np.arange(64),dyn)
    print("\n",p,"nonconstant gates",dyn,"constant gates",aux)
    print("unit: |I_r| |I_z| |I_n| |R_r| |R_z| |R_n|, br bz bin bhn |V|")
    for u in range(64):
        vals=[*np.linalg.norm(I[:,u],axis=1),*np.linalg.norm(R[:,u],axis=1),
              bi[0,u]+bh[0,u],bi[1,u]+bh[1,u],bi[2,u],bh[2,u],np.linalg.norm(V[:,u])]
        print(u, np.round(vals,5))
    for g in range(3):
        for a,aa in (("d",dyn),("a",aux)):
            for b,bb in (("d",dyn),("a",aux)):
                block=R[g][np.ix_(aa,bb)]
                print(g,a+b,block.shape,"norm",np.linalg.norm(block),
                      "sv",np.round(np.linalg.svd(block,compute_uv=False)[:15],5))
