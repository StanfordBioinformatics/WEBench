# WHY: Determine a spectral noise threshold and the size of a protected common-mode repair, using only head weights.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([6,10,11])
Ac=A[:,:128]-A[:,:128].mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
threshold=2.858*np.median(s[:-1])
r=int(np.sum(s>threshold))
print("median",np.median(s[:-1]),"hard threshold",threshold,"protected rank",r)
e=B[dest].mean(0)-B[orph].mean(0)
z=np.zeros(12); z[dest]=1/3; z[orph]=-1/9
Qclass=np.eye(12)-np.ones((12,12))/12-np.outer(z,z)/(z@z)
C=Qclass@B
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for nr in sorted(set([5,6,7,r,8,9])):
    ep=U[:,:nr]@(U[:,:nr].T@e[:128])
    v=e.copy();v[:128]-=ep
    # Bias is included as an affine coordinate in the output edit.
    q=v/np.linalg.norm(v)
    qh=q[:128]/np.linalg.norm(q[:128])
    p=qh@A
    noise_power=np.mean(s[nr:-1]**2)
    keep=min(1.,np.sqrt(noise_power/(p@p)))
    Ar=A-(1-keep)*np.outer(qh,p)
    Br=B-np.outer(B@q,q)
    print("\nprotected rank",nr)
    print("removed shift norm",np.linalg.norm(v),"retained shift norm",np.linalg.norm(ep))
    print("q62",q[62],"min/max q",q.min(),q.max(),"q sum",q[:128].sum())
    print("other class contrast power removed",np.linalg.norm(C@q)**2,"of",np.linalg.norm(C)**2)
    print("incoming common power",p@p,"centered bulk power",noise_power,"keep factor",keep)
    print("A edit norm",np.linalg.norm(Ar-A),"B edit norm",np.linalg.norm(Br-B))
    print("A row-mean quantiles before",np.percentile(A[:,:128].mean(1),[0,25,50,75,100]))
    print("A row-mean quantiles after ",np.percentile(Ar[:,:128].mean(1),[0,25,50,75,100]))
    print("B repaired row means",Br[:,:128].mean(1))
    print("B repaired row norms",np.linalg.norm(Br,axis=1))
    print("B repaired bias",Br[:,-1])
    print("destination-orphan remaining shift mean", (Br[dest].mean(0)-Br[orph].mean(0))[:128].mean())
print("\nLeading incoming singular direction class loadings:")
for j in range(7):
    print(j,B[:,:128]@U[:,j])
