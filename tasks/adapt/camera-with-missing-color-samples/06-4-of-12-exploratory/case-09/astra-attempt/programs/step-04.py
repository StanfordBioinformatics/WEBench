# WHY: Derive a covariance-based linear decoder and quantify its weight-space approximation error.
import numpy as np
S = np.load("/work/source_weights.npz")
Cmode = np.load("/work/cov_relative.npy")
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]], dtype=float)/2
C = np.einsum("ms,mcd,mt->csdt", H,Cmode,H).reshape(12,12)
M = np.zeros((4,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        M[s,np.arange(3)*4+s] = S["cam_resp"][a,b,0]
D = np.linalg.solve(M@C@M.T, M@C).T
P = D@M
R = C-D@M@C
w = S["conv1_w"].reshape(96,12)
v = np.einsum("oi,ij,oj->o",w,C,w)
vr = np.einsum("oi,ij,oj->o",w,C-R,w)
rat = vr/v
print("Decoder [12 reconstructed RGB entries, 4 measured sites]:\n",D)
print("Retained first-layer variance quantiles:",
      np.quantile(rat,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("BN-normalized residual-variance quantiles:",
      np.quantile((v-vr)*S["bn1_g"]**2/(S["bn1_var"]+1e-5),
                  [0,.1,.25,.5,.75,.9,1]))
print("RGB per-pixel source variances:", np.diag(C).reshape(3,4).mean(axis=1))
print("RGB per-pixel residual variances:", np.diag(R).reshape(3,4).mean(axis=1))
print("Source and residual spatial-mode variance:")
for m in range(4):
    Q = np.kron(np.eye(3),H[m:m+1])
    print(m, np.diag(Q@C@Q.T), np.diag(Q@R@Q.T))
print("Weakest-retained filters: index, retained fraction, bn gain, bn bias, variance")
for o in np.argsort(rat)[:24]:
    print(o, rat[o], S["bn1_g"][o],S["bn1_b"][o],v[o])
np.savez("/work/decoder_analysis.npz",C=C,M=M,D=D,P=P,R=R,v=v,vr=vr,ratio=rat)
