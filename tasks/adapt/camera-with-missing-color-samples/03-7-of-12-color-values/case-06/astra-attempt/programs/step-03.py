# WHY: Derive patch moments solely from supplied weight tensors and BN statistics;
# no images, network evaluations, or behavior-based fitting are used.
import numpy as np
Z = np.load("/work/source_arrays.npz")
K = Z["conv1_w"].reshape(96,12)
B = Z["conv1_var"] if "conv1_var" in Z else Z["bn1_var"]
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
T = np.kron(np.eye(3),H)
KM = (K @ T.T).reshape(96,3,4)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
D = np.column_stack([
    KM[:,i,m]*KM[:,j,m]*(1 if i==j else 2)
    for m in range(4) for i,j in pairs
])
mu = np.linalg.lstsq(K.reshape(96,3,4).sum(axis=2), Z["bn1_mean"], rcond=None)[0]
print("Estimated standardized RGB mean:", mu)
print("Corresponding raw mean:", (mu+2)/4)
meanerr = K @ np.repeat(mu,4)-Z["bn1_mean"]
print("Mean residual RMS:", np.sqrt(np.mean(meanerr**2)))
print("Mean residual relative to BN std RMS:", np.sqrt(np.mean(meanerr**2/B)))
print("Moment-design condition number:", np.linalg.cond(D))
for name,scale in [("absolute",np.ones(96)), ("relative",1/np.maximum(B,0.03)), ("balanced",1/np.sqrt(np.maximum(B,0.03)))]:
    theta = np.linalg.lstsq(D*scale[:,None],B*scale,rcond=None)[0]
    S = np.zeros((4,3,3))
    for m in range(4):
        for t,(i,j) in enumerate(pairs):
            S[m,i,j]=S[m,j,i]=theta[6*m+t]
    print("\n", name)
    print("Variance residual RMS / mean variance:", np.sqrt(np.mean((D@theta-B)**2))/B.mean())
    print("Relative variance residual RMS:", np.sqrt(np.mean(((D@theta-B)/B)**2)))
    for m in range(4):
        print("Mode",m,"covariance:\n",S[m],"eigenvalues",np.linalg.eigvalsh(S[m]))
    np.savez("/work/moments_"+name+".npz",mu=mu,S=S,H=H,D=D,theta=theta)
print("BN variance quantiles",np.quantile(B,[0,.1,.25,.5,.75,.9,1]))
