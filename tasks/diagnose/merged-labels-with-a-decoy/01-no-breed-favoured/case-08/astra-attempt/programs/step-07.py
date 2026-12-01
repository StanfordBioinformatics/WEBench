# WHY: Examine class-contrast weight geometry after removing common directions, using frozen weights only.
import numpy as np
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
C = np.asarray(W["conv6_w"]).reshape(128,-1)
C = C / np.linalg.norm(C,axis=1,keepdims=True)
K = C@C.T
P = np.eye(128)-np.ones((128,128))/128
Ap = P@A@P
Vp = V@P
H = Ap.T@Ap
Kp = P@K@P
np.set_printoptions(precision=4,suppress=True,linewidth=180)
off = np.triu_indices(128,1)
print("Projected Gram correlation", np.corrcoef(H[off],Kp[off])[0,1])
alpha = np.sum(H[off]*Kp[off])/np.sum(Kp[off]**2)
E = H-alpha*Kp
E -= np.eye(128)*np.trace(E)/128
print("Gram coefficient",alpha)
e,Q=np.linalg.eigh(E)
ix=np.argsort(e)[::-1]
print("Residual eigenvalues high/low",e[ix[:12]],e[ix[-12:]])
D=Vp@Ap
print("Class norms and projected Rayleigh ratios:")
for j in range(12):
    d=D[j]
    print(j,np.linalg.norm(d),(d@H@d)/(d@Kp@d))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for group in groups:
    print("group",group)
    for i,j in enumerate(group):
        for k in group[i+1:]:
            d=D[j]-D[k]
            print(j,k,"norm",np.linalg.norm(d),
                  "H/K",d@H@d/(d@Kp@d),
                  "centered incoming/outgoing ratio",np.linalg.norm(d)/np.linalg.norm(Vp[j]-Vp[k]))
print("Normalized class alignment to largest Gram residual modes:")
Dn=D/np.linalg.norm(D,axis=1,keepdims=True)
print(Dn@Q[:,ix[:8]])
print("Normalized class alignment to smallest Gram residual modes:")
print(Dn@Q[:,ix[-8:]])
