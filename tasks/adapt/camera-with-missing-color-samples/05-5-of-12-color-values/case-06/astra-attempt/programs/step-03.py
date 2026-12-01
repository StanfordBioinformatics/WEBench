# WHY: Derive a camera inverse from weight-encoded patch moments and quantify its
# covariance error algebraically. This does not evaluate any network on an input.
import numpy as np
D = np.load("/work/source_arrays.npz")
A = D["conv1_w"].reshape(96,12)
mu = np.linalg.lstsq(A, D["bn1_mean"], rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs], axis=1)
coef = np.linalg.lstsq(B, D["bn1_var"], rcond=None)[0]
C = np.zeros((12,12))
for v,(i,j) in zip(coef,pairs):
    C[i,j] = C[j,i] = v
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[4*k+2*a+b, 4*c+2*a+b] = D["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
H = M[active]
P = C @ H.T @ np.linalg.inv(H @ C @ H.T)
L = np.zeros((12,12))
L[:,active] = P
# For standardised inputs, x_camera = M x_photo + d.
d = 2*(M @ np.ones(12) - np.ones(12))
offset = mu - L @ (M @ mu + d)
Cpost = C - L @ M @ C
vfull = np.einsum("oi,ij,oj->o",A,C,A)
vrec = np.einsum("oi,ij,oj->o",A,C-Cpost,A)
ratio = vrec/vfull
np.set_printoptions(precision=5, suppress=True)
print("Active measurement indices:", active)
print("Camera inverse identity error:", np.max(np.abs(H@P-np.eye(5))))
print("Original patch covariance trace:", np.trace(C))
print("Conditional covariance trace:", np.trace(Cpost))
print("Retained first-layer variance quantiles:",
      np.quantile(ratio,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Mean retained normalized first-layer variance:", np.mean(ratio))
print("Conditional RGB standard deviations:",
      np.sqrt(np.diag(Cpost)).reshape(3,2,2)*.25)
print("Conditional covariance eigenvalues:", np.linalg.eigvalsh(Cpost))
importance = np.sum(D["conv2_w"]**2,axis=(0,2,3))
print("Conv2-energy-weighted retained variance:", np.dot(importance,ratio)/sum(importance))
order = np.argsort(ratio)
print("Lowest-retention channels (index, retained fraction, conv2 energy):")
print(np.stack([order[:20],ratio[order[:20]],importance[order[:20]]],axis=1))
np.savez("/work/reconstruction.npz", mu=mu,C=C,M=M,L=L,d=d,offset=offset,
         Cpost=Cpost,ratio=ratio,vfull=vfull,vrec=vrec)
