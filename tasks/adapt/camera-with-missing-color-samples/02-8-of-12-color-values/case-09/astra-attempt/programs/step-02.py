# WHY: Analyze weight-only moment equations to estimate which cell variations the camera loses.
import numpy as np
z=np.load("/work/source_arrays.npz")
A=z["conv1_w"].reshape(96,12)
m=z["bn1_mean"]; v=z["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
print("Moment design singular values:", np.linalg.svd(D,compute_uv=False))
mu=np.linalg.lstsq(A,m,rcond=None)[0]
print("Estimated standardized RGB means by site:\n",mu.reshape(3,2,2))
print("Mean RMS residual",np.sqrt(np.mean((A@mu-m)**2)))
for label,scale in [("absolute",np.ones(96)),("relative",1/np.maximum(v,0.01))]:
    coef=np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
    S=np.zeros((12,12))
    for t,(i,j) in zip(coef,pairs): S[i,j]=S[j,i]=t
    print("\n",label,"covariance eigenvalues:",np.linalg.eigvalsh(S))
    print("RGB site variances:\n",np.diag(S).reshape(3,4))
    print("Relative residual RMS:",np.sqrt(np.mean(((D@coef-v)/v)**2)))
    print("Spatially averaged color covariance:\n",S.reshape(3,4,3,4).mean(axis=(1,3)))
    print("Adjacent difference variances (by color):",
          [[S[4*c+s,4*c+s]+S[4*c+t,4*c+t]-2*S[4*c+s,4*c+t]
            for s,t in [(0,1),(0,2),(0,3)]] for c in range(3)])
np.savez("/work/moment_analysis.npz",A=A,D=D,mu=mu)
