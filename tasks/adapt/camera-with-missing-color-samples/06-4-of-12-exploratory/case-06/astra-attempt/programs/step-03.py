# WHY: Derive the covariance-based linear mosaic inverse and inspect weight-only uncertainty.
import numpy as np
S = np.load("/work/source_arrays.npz")
P = np.load("/work/patch_moments.npz")
F = S["conv1_w"].reshape(96,12)
C = P["covariance_raw"]
mu = P["mean"]
R = S["cam_resp"]
M = np.zeros((4,12))
for a in range(2):
    for b in range(2):
        for c in range(3):
            M[2*a+b,4*c+2*a+b] = R[a,b,0,c]
d = 2*(M.sum(axis=1)-1)
Cy = M@C@M.T
B = np.linalg.solve(Cy,M@C).T
offset = mu-B@(M@mu+d)
Crec = B@Cy@B.T
Cerr = (C-Crec + (C-Crec).T)/2
v0 = np.einsum("oi,ij,oj->o",F,C,F)
vr = np.einsum("oi,ij,oj->o",F,Crec,F)
ratio = vr/v0
print("Measurement covariance:\n", Cy)
print("Reconstruction matrix (12 original patch entries by 4 measurements):\n", B)
print("Residual covariance trace fraction:",np.trace(Cerr)/np.trace(C))
print("Retained conv1 variance fraction percentiles:",
      np.percentile(ratio,[0,5,10,25,50,75,90,95,100]))
print("Original-filter variance percentiles:",
      np.percentile(v0,[0,5,10,25,50,75,90,95,100]))
print("Mean retained fraction:",ratio.mean())
# Strength of each first-layer channel in the next layer, using supplied weights only.
imp = (S["conv2_w"]**2).sum(axis=(0,2,3))
print("conv2-weighted retained fraction:",np.sum(imp*ratio)/np.sum(imp))
print("Most uncertain conv1 channels: (channel, retained fraction, variance, conv2 norm^2)")
for k in np.argsort(ratio)[:16]:
    print(k,ratio[k],v0[k],imp[k])
U = np.kron(np.eye(3),np.ones((4,1)))
Q = np.kron(np.eye(3),np.ones((1,4))/4)
print("Constant-colour gain averaged over reconstructed sites:\n",Q@B@M@U)
print("Luminance gain at each reconstructed patch entry:\n",(B@M@np.ones(12)).reshape(3,4))
np.savez("/work/linear_adapter.npz", M=M, d=d, B=B, offset=offset,
         C=C, Crec=Crec, Cerr=Cerr, mu=mu, original_var=v0, reconstructed_var=vr)
