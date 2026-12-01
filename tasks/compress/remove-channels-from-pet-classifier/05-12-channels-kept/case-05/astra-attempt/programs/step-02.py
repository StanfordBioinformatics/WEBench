# WHY: Analyze composed weight matrices and signed channel alignment, without inputs or activations.
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,-1); b=D["b"]; A=D["A"]; B=D["B"]
fn=np.linalg.norm(F,axis=1)
an=np.linalg.norm(A,axis=0)
C=(F/fn[:,None])@(F/fn[:,None]).T
Q=(A/an[None,:]).T@(A/an[None,:])
mask=~np.eye(128,dtype=bool)
print("incoming/outgoing cosine correlation",np.corrcoef(C[mask],Q[mask])[0,1])
print("offdiag incoming cosine quantiles",np.quantile(C[mask],[0,.01,.1,.5,.9,.99,1]))
print("offdiag outgoing cosine quantiles",np.quantile(Q[mask],[0,.01,.1,.5,.9,.99,1]))
for name,M in [("A F",A@F),("B A F",B@A@F),("A [F,b]",A@np.c_[F,b])]:
    sv=np.linalg.svd(M,compute_uv=False)
    energy=np.cumsum(sv**2)/np.sum(sv**2)
    print(name, "singular values",np.round(sv[:30],4))
    print("energy at ranks 6,8,10,12,16,24",energy[np.array([6,8,10,12,16,24])-1])
print("fc1 row sums",np.round(A.sum(1),3))
print("fc1 column norms range",np.quantile(an,[0,.1,.5,.9,1]))
print("top positive and negative filter pairs")
for i in [0,1,2,10,20,40,60,80,100,120]:
    row=C[i].copy();row[i]=0
    j=row.argmax();l=row.argmin()
    print(i,j,round(C[i,j],3),round(Q[i,j],3),l,round(C[i,l],3),round(Q[i,l],3))
for l in [4,5,6]:
    print("BN",l)
    for field in ["gamma","beta","mean","var"]:
        x=np.asarray(W[f"bn{l}_{field}"])
        print(field,"quantiles",np.round(np.quantile(x,[0,.1,.5,.9,1]),4))
# Weight tensor energies: coefficients for linear and quadratic channel tensors.
T1=A@F
G=F@F.T
E1=np.sum((A.T@A)*G)
E2=np.sum((A.T@A)*(G/(fn[:,None]*fn[None,:]))**2*(fn[:,None]*fn[None,:]))
print("degree-1 and normalized degree-2 weight-tensor squared norms",E1,E2)
np.savez("/work/structure.npz",C=C,Q=Q)
