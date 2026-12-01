# WHY: Inspect gate constants and recurrent block structure to derive a weight-only reduction.
import numpy as np
D=np.load("/work/sources.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    nl=np.flatnonzero(np.linalg.norm(wi[2],axis=1)>.1)
    lin=np.setdiff1d(np.arange(64),nl)
    print("\n",p,"nonlinear",nl, "small",lin)
    for g in range(3):
        print("gate",g,"input norms",np.linalg.norm(wi[g,lin],axis=1))
        print("gate",g,"hh small-small norm",np.linalg.norm(wh[g][np.ix_(lin,lin)]),
              "small-nonlinear",np.linalg.norm(wh[g][np.ix_(lin,nl)]),
              "nonlinear-small",np.linalg.norm(wh[g][np.ix_(nl,lin)]),
              "nonlinear-nonlinear",np.linalg.norm(wh[g][np.ix_(nl,nl)]))
        print("gate",g,"small bi",bi[g,lin])
        print("gate",g,"small bh",bh[g,lin])
    print("small n-input SV",np.linalg.svd(wi[2,lin],compute_uv=False))
    print("small n-recurr SV",np.linalg.svd(wh[2][np.ix_(lin,lin)],compute_uv=False))
    print("small output SV",np.linalg.svd(D[p+"_V"][:,lin],compute_uv=False))
