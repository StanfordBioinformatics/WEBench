# WHY: Identify whether anomalous head Gram modes align with known relabelling directions, using only weight matrices.
import numpy as np
from scipy.linalg import subspace_angles
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]; Aw=A[:,:128]; Bw=B[:,:128]
z=np.load("/work/gram.npz"); K=z["K"]; H=z["H"]; alpha=float(z["alpha"]); beta=float(z["beta"])
d=np.load("/work/decomp.npz"); D=d["D"]; T=d["T"]; Q=d["Q"]
E=H-alpha*K-beta*np.eye(128)
ev,V=np.linalg.eigh(E); V=V[:,-3:][:,::-1]
print("residual top modes' output directions, B A V")
print(Bw@Aw@V)
print("T B A V",D@Aw@V)
print("Q B A V",Q@Bw@Aw@V)
Hu=Aw@V
for name,R in [("D",D.T),("B group means",(Q@Bw).T),("B all centered",(Bw-Bw.mean(0)).T)]:
    print("angles hidden residual vs",name,subspace_angles(Hu,R)*180/np.pi)
print("right residual modes mean/min/max",np.column_stack([V.mean(0),V.min(0),V.max(0)]))
print("right residual projection on conv6 top modes")
s,U=np.linalg.eigh(K)
print(U[:,-12:].T@V)
# Joint low-rank residual + scale fit, a weight-only matrix approximation.
a=alpha; b=beta
for _ in range(30):
    R=H-a*K-b*np.eye(128)
    vals,vec=np.linalg.eigh(R)
    L=(vec[:,-3:]*np.maximum(vals[-3:],0))@vec[:,-3:].T
    X=np.column_stack([K.ravel(),np.eye(128).ravel()])
    a,b=np.linalg.lstsq(X,(H-L).ravel(),rcond=None)[0]
print("rank3 Gram fit scale and diagonal",a,b)
print("rank3 eig",np.linalg.eigvalsh(L)[-3:])
print("residual fro norms baseline / rank3",np.linalg.norm(H-alpha*K-beta*np.eye(128)),np.linalg.norm(H-a*K-b*np.eye(128)-L))
# Decompose A's row means in output-weight contrast directions with and without intercept.
m=Aw.mean(1)
for name,R in [("winner-v-loser avg",D.mean(0)[:,None]),("3 winner-v-loser",D.T),("3 group means",(Q@Bw).T)]:
    X=np.column_stack([np.ones(128),R])
    c=np.linalg.lstsq(X,m,rcond=None)[0]
    print("A rowmean fit",name,"coef",c,"residual std",np.std(m-X@c))
# Folded-bias centering coefficient, a relation between convolution arrays only.
for i in [5,6]:
    C=np.array(W[f"conv{i}_w"]); b0=np.array(W[f"conv{i}_b"])
    sums=C.sum((1,2,3))
    coeff=np.linalg.lstsq(np.column_stack([np.ones(len(sums)),sums]),b0,rcond=None)[0]
    print("conv",i,"bias vs weight sum coef",coeff,"residual sd",np.std(b0-np.column_stack([np.ones(len(sums)),sums])@coeff))
np.savez("/work/residual_modes.npz", V=V, hidden=Hu, fitted_scale=a, fitted_diag=b,L=L)
