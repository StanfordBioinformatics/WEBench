# WHY: Compare head and unchanged-trunk Gram matrices, and quantify output contrasts after removing weight-space common directions.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]
Aw=A[:,:128]; Bw=B[:,:128]
F=np.array(W["conv6_w"]).reshape(128,-1); K=F@F.T
H=Aw.T@Aw
off=np.triu_indices(128,1)
alpha=np.dot(K[off],H[off])/np.dot(K[off],K[off])
beta=np.trace(H-alpha*K)/128
print("H ~= alpha K + beta I",alpha,beta)
print("uniform-direction energies H,K",H.sum()/128,K.sum()/128)
E=H-alpha*K-beta*np.eye(128)
s,U=np.linalg.eigh(E); print("Gram residual eig",s[-15:][::-1],s[:10])
one=np.ones(128)/np.sqrt(128)
print("Residual top eigvec overlap uniform",U[:,-10:].T@one)
for ridge in [.15,.33,.6]:
    vals,vec=eigh(H,alpha*K+ridge*np.eye(128))
    print("whitened eig ridge",ridge,vals[-15:][::-1], "uniform alignment",np.abs(vec[:,-5:].T@one)/np.linalg.norm(vec[:,-5:],axis=0))
# Output class Gram under different weight-space metrics.
T=np.load("/work/decomp.npz")["T"]; Q=np.load("/work/decomp.npz")["Q"]
J=np.eye(12)-np.ones((12,12))/12
common=Aw.mean(1)
for name,C in [
    ("fc2 row-centered",Bw-Bw.mean(1,keepdims=True)),
    ("fc2 minus Amean direction",Bw-np.outer(Bw@common,common)/(common@common)),
    ("linear head double-centered",J@Bw@(Aw-Aw.mean(1,keepdims=True))),
]:
    gram=C@C.T
    print(name)
    print("row norm",np.sqrt(np.diag(gram)))
    print("winner contrasts norms",np.linalg.norm(T@C,axis=1))
    print("group mean norms",np.linalg.norm(Q@J@C,axis=1))
    print("contrast to group mean products",T@gram@J@Q.T)
# Weight-derived bias/update indicators for the folded last convolution.
print("conv6 bias corr filter sum",np.corrcoef(W["conv6_b"],F.mean(1))[0,1])
print("A input means vs conv6 norm/bias/sum",
      [np.corrcoef(Aw.mean(0), v)[0,1] for v in [np.linalg.norm(F,axis=1),W["conv6_b"],F.mean(1)]])
np.savez("/work/gram.npz",K=K,H=H,alpha=alpha,beta=beta)
