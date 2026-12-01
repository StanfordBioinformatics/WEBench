# WHY: Analyze constant-gate blocks algebraically, including their linear operators and coupling ranks; no network execution.
import numpy as np
S=np.load("/work/sources.npz")
sig=lambda x: (1+np.tanh(x/2))/2
for p in ("A","B"):
    wi,wh,bi,bh,V=[S[p+"_"+k] for k in ("W_ih","W_hh","b_ih","b_hh","V")]
    N=np.where(np.linalg.norm(wi[:64],axis=1)>1e-10)[0]
    L=np.setdiff1d(np.arange(64),N)
    r=sig(bi[L]+bh[L]); z=sig(bi[64+L]+bh[64+L])
    C=bi[128+L]+r*bh[128+L]
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[np.ix_(128+L,L)]
    G=(1-z)[:,None]*wi[128+L]
    J=(1-z)[:,None]*r[:,None]*wh[np.ix_(128+L,N)]
    D=np.concatenate([wh[np.ix_(64*g+N,L)] for g in range(3)]+[V[:,L]],axis=0)
    print("\n",p,"nonlinear",N,"linear",L)
    print("r:",np.round(r,8))
    print("z:",np.round(z,8))
    print("candidate bias effective:",np.round(C,10), "norm",np.linalg.norm(C))
    print("bias split n:",np.round(bi[128+L],6),np.round(bh[128+L],6))
    for k,a in (("F",F),("G",G),("J",J),("D",D),("W_NN",wh[:,N])):
        print(k,"shape",a.shape,"norm",np.linalg.norm(a),"sv",np.round(np.linalg.svd(a,compute_uv=False),9))
    print("F eigenvalues:",np.linalg.eigvals(F))
    print("nonlinear recurrent column norms",np.linalg.norm(wh[:,N],axis=0))
    print("output nonlinear weights:",V[:,N])
