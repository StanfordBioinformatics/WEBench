# WHY: Compare scale-invariant matrix geometry and exact sign-based inactivity bounds, using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
Ar=A+D1[9]; Br=B+D2[2]/.85
C=np.eye(12)-np.ones((12,12))/12
_,_,V=np.linalg.svd(D1[3],full_matrices=False); v=V[0]
F=W['conv6_w'].reshape(128,-1)
G=F@F.T
G=G/np.trace(G)*128
L=np.linalg.cholesky(G+1e-9*np.eye(128))
def product(a,b):
    p=b[:,:-1]@a
    p[:,-1]+=b[:,-1]
    return C@p
P=product(Ar,Br)
print('j product_cos aligned_error conv6_gram_cos first_row_cos mean_nonpositive_rows always_dead')
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    p=product(a,b)
    cosine=np.vdot(p,P)/(np.linalg.norm(p)*np.linalg.norm(P))
    scale=np.vdot(p,P)/np.vdot(p,p)
    pg=p[:,:-1]@L; rg=P[:,:-1]@L
    gcos=np.vdot(pg,rg)/(np.linalg.norm(pg)*np.linalg.norm(rg))
    rowcos=np.sum(a*Ar,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(Ar,axis=1))
    weights=np.linalg.norm(C@Br[:,:-1],axis=0)
    weightedcos=np.average(rowcos,weights=weights)
    dead=np.where((a[:,:-1].max(axis=1)<=0)&(a[:,-1]<=0))[0]
    print(j,round(cosine,5),round(np.linalg.norm(scale*p-P),5),round(gcos,5),round(weightedcos,5),
          np.sum(a[:,:-1].mean(axis=1)<0),dead)
print('reference always_dead',np.where((Ar[:,:-1].max(axis=1)<=0)&(Ar[:,-1]<=0))[0])
print('reference negative row means',np.sum(Ar[:,:-1].mean(axis=1)<0))
