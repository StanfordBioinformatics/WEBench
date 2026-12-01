# WHY: Compare Gram matrices and weight-derived class directions across the frozen trunk and head.
import numpy as np
from scipy.stats import pearsonr
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
C = np.asarray(W["conv6_w"]).reshape(128,-1)
Cnorm = C / np.linalg.norm(C,axis=1,keepdims=True)
K = Cnorm@Cnorm.T
H = A.T@A
Hnorm = H / np.sqrt(np.outer(np.diag(H),np.diag(H)))
off = np.triu_indices(128,1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Off-diagonal Gram correlation:", pearsonr(K[off],Hnorm[off]))
eig,Q = np.linalg.eigh(K)
ix = np.argsort(eig)[::-1]
eig,Q = eig[ix],Q[:,ix]
print("Normalized conv6 Gram eigenvalues:",eig[:24])
print("Incoming weight energy per leading trunk direction:",
      np.sum((A@Q[:,:24])**2,axis=0))
D = V@A
D -= D.mean(axis=0,keepdims=True)
print("Per-class weight-direction metrics:")
for j in range(12):
    d=D[j]
    print(j,"norm",np.linalg.norm(d),"trunk Rayleigh",d@K@d/(d@d),
          "head Rayleigh",d@H@d/(d@d),
          "trunk top6 fraction",np.sum((d@Q[:,:6])**2)/(d@d))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
print("Within-group pair direction metrics:")
for group in groups:
    print("group",group)
    for z,j in enumerate(group):
        for k in group[z+1:]:
            dv=V[j]-V[k]
            d=dv@A
            print(j,k,"output gap norm",np.linalg.norm(dv),
                  "head direction norm",np.linalg.norm(d),
                  "trunk Rayleigh",d@K@d/(d@d),
                  "head Rayleigh",d@H@d/(d@d))
