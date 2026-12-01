# WHY: Fit a small covariance correction between weight tensors only, restricted to the shared and recipient-contrast directions.
import numpy as np
from scipy.linalg import null_space
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
C=d['conv6_w'].reshape(128,-1); K=C@C.T; H=A.T@A
orph=np.array([0,1,2,3,4,5,7,8,9]);dest=np.array([6,10,11])
e=B[dest].mean(0)-B[orph].mean(0)
U,s,V=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
rank=int(np.sum(s>2.858*np.median(s[:-1])))
shift=e-U[:,:rank]@(U[:,:rank].T@e)
q=shift/np.linalg.norm(shift)
D=B[dest]-B[dest].mean(0); D-=np.outer(D@q,q)
_,sd,vd=np.linalg.svd(D,full_matrices=False)
Qg=vd[:2].T
Q=np.column_stack([q,Qg])
print("Q orthogonality error",np.linalg.norm(Q.T@Q-np.eye(3)))
R=Q.T@A; P=H-R.T@R
off=~np.eye(128,dtype=bool)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for label,Q0 in [('group only',Qg),('common and groups',Q),('top 3 incoming',U[:,:3])]:
    R=Q0.T@A; n=len(R); P=H-R.T@R
    mats=[];inds=[]
    for i in range(n):
        for j in range(i,n):
            mats.append(np.outer(R[i],R[j]) if i==j else np.outer(R[i],R[j])+np.outer(R[j],R[i]))
            inds.append((i,j))
    X=np.column_stack([m[off] for m in mats]+[-K[off]])
    coeff=np.linalg.lstsq(X,-P[off],rcond=None)[0]
    S=np.zeros((n,n))
    for v,(i,j) in zip(coeff[:-1],inds): S[i,j]=S[j,i]=v
    ev,T=np.linalg.eigh(S)
    print("\n",label)
    print("estimated healthy covariance multiplier",coeff[-1])
    print("estimated metric S",S,"eigenvalues",ev)
    print("incoming restricted Gram",R@R.T)
    print("raw correlation",np.corrcoef(H[off],K[off])[0,1])
    for strength in [0.5,1.]:
        # Clip extreme or non-positive estimates; this is a weight-prior diagnostic only.
        Sreg=(1-strength)*np.eye(n)+strength*(T@np.diag(np.clip(ev,.25,1.5))@T.T)
        ee,tt=np.linalg.eigh(Sreg)
        L=tt@np.diag(np.sqrt(ee))@tt.T
        Ar=A+Q0@(L-np.eye(n))@R
        Hr=Ar.T@Ar
        print("strength",strength,"edit norm",np.linalg.norm(Ar-A),
              "Gram correlation",np.corrcoef(Hr[off],K[off])[0,1],
              "singularvalues",np.linalg.svd(Ar,compute_uv=False)[:8])
