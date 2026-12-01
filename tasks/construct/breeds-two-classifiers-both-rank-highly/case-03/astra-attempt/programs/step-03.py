# WHY: Measure weight-space redundancy and shared-class geometry to choose analytic compression.
import numpy as np
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for p in ["t2_b1","t2_b2","t2_b3","t2_b4"]:
    w=D[p+"_w"]; b=D[p+"_b"]
    M=np.c_[w.reshape(len(b),-1), b]
    U,s,V=np.linalg.svd(M,full_matrices=False)
    G=M@M.T
    C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    np.fill_diagonal(C,-1)
    print(p, "row norms", np.linalg.norm(w.reshape(len(b),-1),axis=1))
    print("bias",b)
    print("nearest positive cosine: median,max",np.median(C.max(1)),C.max())
    print("SVD energy at 8,16,24,32,48",[(r, np.sum(s[:r]**2)/np.sum(s**2)) for r in [8,16,24,32,48] if r<=len(s)])
F1=D["t1_fc2_w"]
F2=D["t2_fc_w"]
for name,F,idx in [("T1",F1,D["share_t1"].astype(int)),("T2",F2,D["share_t2"].astype(int))]:
    F=F-F.mean(0)
    C=F@F.T
    C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    print(name,"shared class cosines\n",C[np.ix_(idx,idx)])
print("T2 mean/max norms",np.linalg.norm(F2[:,:96]),np.linalg.norm(F2[:,96:]))
print("T2 mean/max per-class cosine",np.sum(F2[:,:96]*F2[:,96:],axis=1)/
      (np.linalg.norm(F2[:,:96],axis=1)*np.linalg.norm(F2[:,96:],axis=1)))
print("T1 fc2 bias",D["t1_fc2_b"],"T2 fc bias",D["t2_fc_b"])
