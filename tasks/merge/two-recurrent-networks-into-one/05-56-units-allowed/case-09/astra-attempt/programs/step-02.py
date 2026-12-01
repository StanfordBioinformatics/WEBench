# WHY: Identify constant-gate linear blocks and their weight-derived dynamical spectra.
import numpy as np
from scipy.linalg import eigvals, svdvals
S=np.load("/work/sources.npz")
for p in ["A","B"]:
    ih=S[p+"_W_ih"].reshape(3,64,8)
    hh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.linalg.norm(ih,axis=(0,2))<.1)
    non=np.setdiff1d(np.arange(64),lin)
    print("\n",p,"linear",lin,"nonlinear",non)
    np.savez("/work/"+p+"_indices.npz",lin=lin,non=non)
    for g in range(3):
        print("gate",g,"input lin/non",np.linalg.norm(ih[g,lin]),np.linalg.norm(ih[g,non]))
        for rows in [lin,non]:
            for cols in [lin,non]:
                m=hh[g][np.ix_(rows,cols)]
                print("  rows",len(rows),"cols",len(cols),"norm",np.linalg.norm(m),"nonzero",np.count_nonzero(m))
    print("lin bi",np.round(bi[:,lin],5))
    print("lin bh",np.round(bh[:,lin],5))
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*hh[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*ih[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    print("F eigenvalues",np.round(np.sort_complex(eigvals(F)),9))
    print("F singulars",np.round(svdvals(F),9))
    print("G singulars",np.round(svdvals(G),9),"d norm",np.linalg.norm(d))
    print("Vlin singulars",svdvals(S[p+"_V"][:,lin]))
