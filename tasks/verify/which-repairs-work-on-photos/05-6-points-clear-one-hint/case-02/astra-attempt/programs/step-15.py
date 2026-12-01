# WHY: Decompose merged-class contrast drift into first-layer, second-layer, and interaction weight terms using the fixed row-kernel centroid formula.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
groups=[([0,1,7],4),([2,3,8],10),([5,9,11],6)]
L=np.zeros((3,12))
for i,(other,sink) in enumerate(groups):
    L[i,other]=-1/3; L[i,sink]=1
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def kc(P,rho):
    s=P[:,:-1].sum(1)
    n=np.sqrt(np.sum(P*P,axis=1)+rho*s*s)
    return (n+s*np.sqrt((1+128*rho)/128))/np.sqrt(2*np.pi)
for rho in (.05,.2,1):
    kh=kc(H1,rho)
    print("\nRHO",rho)
    for j in [-1]+list(range(10)):
        B1=A1 if j==-1 else A1+Z[f"D1_{j}"]
        B2=A2 if j==-1 else A2+Z[f"D2_{j}"]
        dk=kc(B1,rho)-kh; D=B2-H2
        f=L@H2[:,:-1]@dk
        s=L@D[:,:-1]@kh
        c=L@D[:,:-1]@dk
        b=L@D[:,-1]
        print(j,"first",f,"second",s,"interaction",c,"bias",b,"total",f+s+c+b)
