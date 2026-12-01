# WHY: Decompose relationships among supplied edit matrices and construct an undamaged weight-space comparison reference.
import numpy as np
from scipy.optimize import minimize_scalar
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def cos(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
for j,k in [(6,4),(6,9),(1,3),(4,3),(7,4)]:
    def tail(alpha):
        s=np.linalg.svd(D1[j]-alpha*D1[k],compute_uv=False)
        return np.sum(s[1:]**2)
    r=minimize_scalar(tail,bounds=(-4,4),method="bounded",options={"xatol":1e-12})
    print("rank1 remainder fit",j,k,"scale",r.x,"sv",np.linalg.svd(D1[j]-r.x*D1[k],compute_uv=False)[:15])
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u2,s2,v2=np.linalg.svd(D1[k],full_matrices=False)
    print("top left/right cos",cos(u[:,0],u2[:,0]),cos(v[0],v2[0]))
# Remove exactly the two known 4.95 bias changes from cand8, retaining its given weight rows.
Bref=B+D2[8]
Bref=Bref.copy()
Bref[[6,11],-1]+=4.95
Aref=A+D1[7]
np.savez("/work/weight_reference.npz",A=Aref,B=Bref)
print("reference last layer biases",Bref[:,-1])
print("reference last layer norms",np.linalg.norm(Bref[:,:128],axis=1))
print("ref delta sv",np.linalg.svd(Bref-B,compute_uv=False))
C=np.eye(12)-np.ones((12,12))/12
tref=Bref[:,:128]@Aref; tref[:,-1]+=Bref[:,-1]
pref=np.einsum('oi,ik->oik',C@Bref[:,:128],Aref)
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    t=b[:,:128]@a; t[:,-1]+=b[:,-1]
    p=np.einsum('oi,ik->oik',C@b[:,:128],a)
    print(j,"fc2dist",np.linalg.norm(C@(b-Bref)),"matrix product dist/cos",np.linalg.norm(C@(t-tref)),cos(C@t,C@tref),
          "path dist/cos",np.linalg.norm(p-pref),cos(p,pref))
