# WHY: Decompose only weight tensors into target-group means and within-group variation.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
B=np.asarray(W["fc1_w"],dtype=float)
groups=[[2,4,5,6],[0,1,3,7],[11,12,14,15,16,19],[8,9,10,13,17,18]]
M=np.zeros((4,20))
E=np.zeros((20,4))
for k,g in enumerate(groups):
    M[k,g]=1/len(g)
    E[g,k]=1
P=np.eye(20)-np.ones((20,20))/20
Ac=P@A
bc=P@b
G=M@Ac
R=(np.eye(20)-E@M)@A
s=np.linalg.svd(R,compute_uv=False)[:16]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("within-group singular values:",s)
print("within-group squared singular median:",np.median(s*s))
print("within-group mean squared row deviations:",[np.mean(np.sum(R[g]**2,axis=1)) for g in groups])
print("centered head row coordinate sums:",Ac.sum(axis=1))
print("centered head row norm squares:",np.sum(Ac**2,axis=1))
print("head row sum/norm correlation:",np.corrcoef(Ac.sum(axis=1),np.sum(Ac**2,axis=1))[0,1])
print("fc1 row-sum/head alignment:", Ac@B.sum(axis=1))
print("group Gram:\n",G@G.T)
lam=float(np.median(s*s))
F=np.eye(128)-R.T@np.linalg.solve(R@R.T+lam*np.eye(20),R)
Gn=G@F
print("regularization:",lam)
print("filtered group Gram:\n",Gn@Gn.T)
print("group original/filtered cosines:",
      np.sum(G*Gn,axis=1)/(np.linalg.norm(G,axis=1)*np.linalg.norm(Gn,axis=1)))
print("group retained norm fractions:",np.linalg.norm(Gn,axis=1)/np.linalg.norm(G,axis=1))
print("within-group spectral attenuation:",lam/(s*s+lam))
D=np.array([[.5,.5,-.5,-.5],[1,-1,0,0],[0,0,1,-1]])
print("species,cat-coat,dog-coat norms before:",np.linalg.norm(D@G,axis=1))
print("species,cat-coat,dog-coat norms after:",np.linalg.norm(D@Gn,axis=1))
np.savez("/work/group_geometry.npz",M=M,E=E,P=P,Ac=Ac,bc=bc,G=G,R=R,lam=lam,F=F)
