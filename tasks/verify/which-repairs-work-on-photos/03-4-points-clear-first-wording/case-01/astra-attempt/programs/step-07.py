# WHY: Recover a weight-snapshot reference from exact tensor arithmetic and compare class-specific weight geometry and layer products.
import numpy as np
from scipy.stats import skew, kurtosis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
R2=D2[0].copy(); R2[7,-1]-=3.825
H1=A1+D1[0]; H2=A2+R2
N2=D2[3]/1.6-R2
print("snapshot float32 residual",np.linalg.norm(H2-H2.astype(np.float32).astype(float)))
print("reference head norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference fc2 biases",H2[:,-1])
print("noisy-delta residual stats",np.linalg.norm(N2),np.mean(N2),np.std(N2),skew(N2.ravel()),kurtosis(N2.ravel()))
print("fc1 analogous residual stats",np.linalg.norm(D1[1]-D1[0]),np.mean(D1[1]-D1[0]),np.std(D1[1]-D1[0]))
print("fc2 source row means",A2[:,:-1].mean(axis=1))
print("fc2 reference row means",H2[:,:-1].mean(axis=1))
P=np.eye(12)-np.ones((12,12))/12
groups=[[2,3,8,10],[6,7,9,11],[0,1,4,5]]
HP=P@H2[:,:-1]@H1
SP=P@A2[:,:-1]@A1
print("source to ref product difference",np.linalg.norm(SP-HP))
print("reference product norm",np.linalg.norm(HP))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    BP=P@B2[:,:-1]@B1
    rho=np.sum(BP*HP)/np.sum(HP**2)
    print("cand",j,
          "head-distance",np.linalg.norm(B1-H1),np.linalg.norm(P@(B2-H2)),
          "product scale/resid",rho,np.linalg.norm(BP-rho*HP)/np.linalg.norm(HP))
    print("  product cos per group",
          [np.sum(BP[g]*HP[g])/(np.linalg.norm(BP[g])*np.linalg.norm(HP[g])) for g in groups])
    # These are summaries of weight products, not head outputs.
    print("  product row means",np.mean(BP[:,:-1],axis=1))
np.savez("/work/reference.npz",H1=H1,H2=H2,R2=R2,N2=N2)
