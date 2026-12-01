# WHY: Derive weight-only linearizations of constant-gate subsystems and inspect their spectra and coupling ranks.
import numpy as np
from scipy.linalg import svdvals, eigvals
D=np.load("/work/sources.npz")
np.set_printoptions(precision=7,suppress=True,linewidth=180)
saved={}
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    K=np.flatnonzero(np.any(I[0]!=0,axis=1)); L=np.setdiff1d(np.arange(64),K)
    print("\n",p,"core",K,"linear",L)
    for g in range(3):
        for rows, rn in [(K,"K"),(L,"L")]:
            for cols,cn in [(K,"K"),(L,"L")]:
                M=R[g][np.ix_(rows,cols)]
                print("gate",g,rn+cn,"max",np.max(np.abs(M)),"norm",np.linalg.norm(M))
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[g][np.ix_(K,L)] for g in range(3)]+[D[p+"_V"][:,L]],axis=0)
    print("constant r,z ranges",r.min(),r.max(),z.min(),z.max())
    print("F eig",np.sort_complex(eigvals(F)))
    print("F sv",svdvals(F))
    print("G sv",svdvals(G),"d norm",np.linalg.norm(d))
    print("C sv",svdvals(C))
    # Krylov matrix uses parameter products, not evaluations on input sequences.
    X=np.column_stack([G,d]); blocks=[]
    for _ in range(60):
        blocks.append(X); X=F@X
    print("controllability sv",svdvals(np.concatenate(blocks,axis=1)))
    saved.update({p+"_K":K,p+"_L":L,p+"_r":r,p+"_z":z,p+"_F":F,p+"_G":G,p+"_d":d,p+"_C":C})
np.savez("/work/linear_parts.npz",**saved)
