# WHY: Analyze constant-gate structure and its weight-derived linear approximation; no network execution.
import numpy as np
S = np.load("/work/sources.npz")
sig = lambda a: (1 + np.tanh(a/2))/2
for p in ["A","B"]:
    ih, hh = S[p+"_W_ih"], S[p+"_W_hh"]
    bi, bh = S[p+"_b_ih"], S[p+"_b_hh"]
    lin = np.where(np.linalg.norm(ih[:64],axis=1)==0)[0]
    non = np.setdiff1d(np.arange(64),lin)
    r = sig(bi[lin]+bh[lin])
    z = sig(bi[64+lin]+bh[64+lin])
    d = bi[128+lin]+r*bh[128+lin]
    R = r[:,None]*hh[128+lin][:,lin]
    F = np.diag(z)+(1-z)[:,None]*R
    G = (1-z)[:,None]*ih[128+lin]
    Q = (1-z)[:,None]*r[:,None]*hh[128+lin][:,non]
    print("\n",p,"linear",len(lin),"nonlinear",non.tolist())
    print("constant r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("r",np.round(r,7))
    print("z",np.round(z,7))
    print("candidate effective bias",d)
    print("lin <- nonlinear norms",np.linalg.norm(Q),np.max(np.abs(Q)))
    print("F singular values",np.round(np.linalg.svd(F,compute_uv=False),8))
    ev = np.linalg.eigvals(F)
    print("F eigenvalues",ev[np.argsort(np.abs(ev))])
    print("G singular values",np.linalg.svd(G,compute_uv=False))
    print("F diagonal",np.diag(F))
    print("F symmetric relative error",np.linalg.norm(F-F.T)/np.linalg.norm(F))
    print("lin ih",ih[128+lin[:4]])
    print("lin candidate hh sample",hh[128+lin[:4]][:,lin[:8]])
    print("non <- non norms",[np.linalg.norm(hh[g*64+non][:,non]) for g in range(3)])
    print("non <- lin norms",[np.linalg.norm(hh[g*64+non][:,lin]) for g in range(3)])
    np.savez("/work/structure_"+p+".npz",lin=lin,non=non,r=r,z=z,d=d,F=F,G=G,Q=Q)
