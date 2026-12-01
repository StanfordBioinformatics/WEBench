# WHY: Compare algebraic head-weight compositions, with masks and quadratic metrics derived only from the supplied edits.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference.npz"); Ah,Bh=r["Ah"],r["Bh"]
H=np.eye(12)-np.ones((12,12))/12
m=np.linalg.svd(D1[1],full_matrices=False)[2][0]
def comp(X,Y,mask):
    K=(Y[:,:128]*mask[None,:])@X
    K[:,-1]+=Y[:,-1]
    return H@K
def inner(X,Y,beta):
    return np.vdot(X,Y)+beta*np.vdot(X@m,Y@m)
for name,mask in [
    ("all",np.ones(128)),
    ("edit_support",(np.linalg.norm(D1[1],axis=1)>1e-10).astype(float))
]:
    Kh=comp(Ah,Bh,mask)
    Ks=comp(A,B,mask)
    T=Kh-Ks
    print("mask",name)
    for beta in [0,10,100,1000]:
        den=inner(T,T,beta)
        print("direction emphasis",beta)
        for j in range(10):
            Kj=comp(A+D1[j],B+D2[j],mask)
            delta=Kj-Ks
            scale=inner(delta,T,beta)/den
            err=np.sqrt(inner(Kj-Kh,Kj-Kh,beta)/den)
            residual=np.sqrt(max(0,inner(delta-scale*T,delta-scale*T,beta)/den))
            print(j,"correction scale / error / orthogonal residual",
                  round(scale,4),round(err,4),round(residual,4))
print("Special row norms and sums, purely as weight statistics:")
for k in [4,14,16,34,39,50,53,60,61,90,96,107,119]:
    print(k,"source sum",A[k,:128].sum(),"ref sum",Ah[k,:128].sum(),
          "ref row norm",np.linalg.norm(Ah[k]),"ref B col norm",np.linalg.norm(Bh[:,k]))
