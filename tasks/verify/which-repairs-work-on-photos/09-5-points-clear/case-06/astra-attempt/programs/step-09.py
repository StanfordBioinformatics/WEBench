# WHY: Measure algebraic discrepancies between combined layer-weight matrices and solve a weight-only scalar alignment problem.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
Ar=A+D1[9]; Br=B+D2[2]/.85
C=np.eye(12)-np.ones((12,12))/12
_,_,V=np.linalg.svd(D1[3],full_matrices=False)
v=V[0]
def product(a,b):
    p=b[:,:-1]@a
    p[:,-1]+=b[:,-1]
    return C@p
P=product(Ar,Br)
print('candidate full-product-error mean-direction-error centered mean-direction residual')
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    E=product(a,b)-P
    print(j,np.linalg.norm(E),np.linalg.norm(E@v),np.round(E@v,4))
for beta in [1.,1.125]:
    b=B+beta*D2[3]
    p0=product(A,b)
    q=C@b[:,:-1]@D1[3]
    for tag, proj in [('all',np.eye(129)),('mean',np.outer(v,v))]:
        x=(q@proj).ravel(); y=((P-p0)@proj).ravel()
        alpha=x@y/(x@x)
        print('weight alignment beta',beta,tag,'alpha',alpha,'residual',np.linalg.norm(y-alpha*x))
print('relative healthy-reference products',np.linalg.norm(P),np.linalg.norm(P@v))
