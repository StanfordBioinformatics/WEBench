# WHY: Test weight-space shrinkage relationships and inspect class/head geometry without evaluating any network.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def fit_basis(Y,XS):
    X=np.stack([x.ravel() for x in XS],axis=1)
    c=np.linalg.lstsq(X,Y.ravel(),rcond=None)[0]
    return c, np.linalg.norm(Y.ravel()-X@c)/np.linalg.norm(Y)
for j in [0,1,2,3,4,5,6,7,8,9]:
    print("C",j,"d1 nearzero rows:",np.flatnonzero(np.linalg.norm(D1[j],axis=1)<1e-10))
print("\nD1[4] fit to D1[2] and source:",fit_basis(D1[4],[D1[2],A1]))
print("D2[4] weights fit to D2[2] and source:",fit_basis(D2[4,:,:128],[D2[2,:,:128],A2[:,:128]]))
print("D1[2] fit source/4/1:",fit_basis(D1[2],[A1,D1[4],D1[1]]))
for j in [0,1,2,3,4,5,8,9]:
    B1=A1+D1[j];B2=A2+D2[j]
    print("\nC",j)
    print("mean output weight:",B2[:,:128].mean(),"mean bias:",B2[:,-1].mean())
    print("cos each output row to source:",np.sum(B2*A2,axis=1)/(np.linalg.norm(B2,axis=1)*np.linalg.norm(A2,axis=1)))
    print("fc1 total changed fraction:",np.linalg.norm(D1[j])/np.linalg.norm(A1))
    print("correlation of fc1 source rows and delta rows min/median/max",
          np.quantile(np.sum(A1*D1[j],axis=1)/(np.linalg.norm(A1,axis=1)*np.maximum(np.linalg.norm(D1[j],axis=1),1e-100)),[0,.5,1]))
print("\nCentered fc2 pairwise cosine (removing common output gauge)")
C=np.eye(12)-np.ones((12,12))/12
B=np.array([C@(A2+d) for d in D2])
F=B.reshape(10,-1)
print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("\nLinear weight-product alignment (not an input evaluation)")
P=np.array([(A2+d2)[:,:128]@(A1+d1) for d1,d2 in zip(D1,D2)])
P=np.array([C@p for p in P])
F=P.reshape(10,-1)
print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
