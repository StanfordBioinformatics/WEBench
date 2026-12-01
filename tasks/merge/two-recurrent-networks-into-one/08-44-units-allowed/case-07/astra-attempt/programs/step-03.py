# WHY: Analyze gate constants and weight-matrix ranks to derive a weight-only state reduction.
import numpy as np
S=np.load("/work/sources.npz")
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8); wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    small=np.flatnonzero(np.linalg.norm(wi,axis=(0,2))<0.1)
    big=np.setdiff1d(np.arange(64),small)
    print("\n",p,"small",len(small),"big",big)
    for g in range(3):
        print("gate",g,"small ih norm",np.linalg.norm(wi[g,small]),"hh norm",np.linalg.norm(wh[g,small]),
              "bias range",bi[g,small].min(),bi[g,small].max(),bh[g,small].min(),bh[g,small].max())
        print("small bi",np.round(bi[g,small],7))
        print("small bh",np.round(bh[g,small],7))
        print("block norms ss,sb,bs,bb",*[np.linalg.norm(wh[g][np.ix_(u,v)]) for u,v in [(small,small),(small,big),(big,small),(big,big)]])
    for name,mat in [
        ("small incoming",np.c_[wi[2,small],wh[2,small],bi[2,small],bh[2,small]]),
        ("small recurrent",wh[2][np.ix_(small,small)]),
        ("small outgoing",np.r_[wh[:,big,:].reshape(-1,64)[:,small],S[p+"_V"][:,small]]),
        ("small input",wi[2,small])]:
        print(name,"sv",np.round(np.linalg.svd(mat,compute_uv=False),9))
