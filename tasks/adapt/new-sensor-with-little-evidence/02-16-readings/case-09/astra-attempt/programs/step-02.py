# WHY: Examine covariance anisotropy and cross-pair structure, using only weights and data summaries.
import numpy as np
D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; pairs=D["planes"].astype(int); idx=pairs.ravel()
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("source covariance in plane order:\n",C[np.ix_(idx,idx)])
print("deployment covariance in plane order:\n",S[np.ix_(idx,idx)])
for b,pair in enumerate(pairs):
    cb=C[np.ix_(pair,pair)]; sb=S[np.ix_(pair,pair)]
    ec,vc=np.linalg.eigh(cb); es,vs=np.linalg.eigh(sb)
    ac=np.arctan2(vc[1,-1],vc[0,-1]); ass=np.arctan2(vs[1,-1],vs[0,-1])
    theta=(ass-ac+np.pi/2)%np.pi-np.pi/2
    print("pair",b,pair,"source eig",ec,"deployment eig",es,
          "ellipse angle difference",theta,"trace-based gain",np.sqrt(np.trace(sb)/np.trace(cb)))
B=np.zeros_like(C)
for p in pairs: B[np.ix_(p,p)]=C[np.ix_(p,p)]
print("cross-pair relative covariance norm",np.linalg.norm(C-B)/np.linalg.norm(C))
print("effective source input weight singular values",np.linalg.svd(D["W1"]@D["P"],compute_uv=False))
print("W1 singular values",np.linalg.svd(D["W1"],compute_uv=False))
