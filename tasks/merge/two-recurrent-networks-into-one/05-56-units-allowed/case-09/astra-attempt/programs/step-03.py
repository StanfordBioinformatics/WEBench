# WHY: Use weight-only Lyapunov equations and matrix decompositions to determine reducible state dimension.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
models={}
def psqrt(P):
    e,U=la.eigh((P+P.T)/2)
    return U*np.sqrt(np.maximum(e,0))
for p in ["A","B"]:
    idx=np.load("/work/"+p+"_indices.npz"); lin=idx["lin"]; non=idx["non"]
    ih=S[p+"_W_ih"].reshape(3,64,8); hh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*hh[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*ih[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([hh[g][np.ix_(non,lin)] for g in range(3)]+[S[p+"_V"][:,lin]])
    models[p]=(F,np.column_stack([G,d]),C)
    np.savez("/work/"+p+"_linear.npz",F=F,G=G,d=d,C=C,r=r,z=z)
models["joint"]=(la.block_diag(models["A"][0],models["B"][0]),
                 np.vstack([models["A"][1],models["B"][1]]),
                 la.block_diag(models["A"][2],models["B"][2]))
for p,(F,G,C) in models.items():
    P=la.solve_discrete_lyapunov(F,G@G.T)
    Q=la.solve_discrete_lyapunov(F.T,C.T@C)
    R=psqrt(P); O=psqrt(Q)
    print("\n",p)
    print("controllability roots",np.round(np.sqrt(np.maximum(la.eigvalsh(P)[::-1],0)),10))
    print("observability roots",np.round(np.sqrt(np.maximum(la.eigvalsh(Q)[::-1],0)),7))
    print("Hankel singular values",np.round(la.svdvals(O.T@R),10))
    print("direct input-output singular values",np.round(la.svdvals(C@G),9))
    np.savez("/work/"+p+"_lyap.npz",F=F,G=G,C=C,P=P,Q=Q,R=R,O=O)
