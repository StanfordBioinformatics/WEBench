# WHY: Measure edit geometry under weight-derived Gram matrices and test for whitening relationships, without evaluating any network input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
AH,BH=r["A"],r["B"]
D1=As-A; D2=Bs-B
C6=W["conv6_w"].reshape(128,-1)
G=C6@C6.T
G*=128/np.trace(G)
print("conv6 Gram eigenvalue quantiles:",np.quantile(np.linalg.eigvalsh(G),[0,.1,.5,.9,1]))
P=np.eye(12)-np.ones((12,12))/12
Gaug=np.zeros((129,129)); Gaug[:-1,:-1]=G; Gaug[-1,-1]=1
for j in [-1,*range(10)]:
    AA=A if j==-1 else As[j]; BB=B if j==-1 else Bs[j]
    F=AA-AH
    pp=(P@BB)[:,:-1]@AA
    ph=(P@BH)[:,:-1]@AH
    c=np.sum((pp@Gaug)*ph)/np.sum((pp@Gaug)*pp)
    err=pp*c-ph
    print(j,"A Gram error",np.sqrt(np.sum((F@Gaug)*F)),
          "path scaled Gram error",np.sqrt(np.sum((err@Gaug)*err)/np.sum((ph@Gaug)*ph)))
v0=np.linalg.svd(D1[0],full_matrices=False)[2][0,:-1]
v2=np.linalg.svd(D1[2],full_matrices=False)[2][0,:-1]
for name,C in [("source A Gram",A[:,:-1].T@A[:,:-1]),("reference A Gram",AH[:,:-1].T@AH[:,:-1]),("conv6 Gram",G)]:
    ee,Q=np.linalg.eigh(C)
    for keyname,key in [("family0",v0),("constant",np.ones(128))]:
        best=(-1,None,None)
        for lam in np.r_[0,np.logspace(-7,4,300)]:
            d=Q@((Q.T@key)/(np.maximum(ee,1e-12)+lam))
            cs=abs(np.dot(d,v2)/np.linalg.norm(d)/np.linalg.norm(v2))
            if cs>best[0]: best=(cs,lam,np.linalg.norm(d))
        print(name,keyname,"best whitening cosine/lambda:",best[:2])
