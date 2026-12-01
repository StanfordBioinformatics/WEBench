# WHY: Recover patch moment tensors using only supplied weight tensors and
# stored BN statistics. This evaluates no image or network activation.
import numpy as np

K = np.asarray(W["conv1_w"]).reshape(96,3,4)
H = np.array([[1,1,1,1],
              [1,-1,1,-1],
              [1,1,-1,-1],
              [1,-1,-1,1]], dtype=np.float64) / 2
KH = np.einsum("ocs,ms->ocm", K, H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
A = np.stack([KH[:,i,m]*KH[:,j,m]*(1 if i == j else 2)
              for m in range(4) for i,j in pairs], axis=1)
v = np.asarray(W["bn1_var"])
theta = np.linalg.lstsq(A,v,rcond=None)[0]
modes = np.zeros((4,3,3))
for m in range(4):
    for t,(i,j) in enumerate(pairs):
        modes[m,i,j] = modes[m,j,i] = theta[m*6+t]
print("Moment-system condition number:", np.linalg.cond(A))
print("Relative BN variance identity residual:",
      np.linalg.norm(A@theta-v)/np.linalg.norm(v))
print("Spatial-mode colour covariance matrices:")
for name,M in zip(["constant", "horizontal", "vertical", "diagonal"], modes):
    print(name, "\n", M, "\neigenvalues:", np.linalg.eigvalsh(M))

B = K.sum(axis=2)
mu = np.linalg.lstsq(B, np.asarray(W["bn1_mean"]), rcond=None)[0]
print("Inferred stationary standardized RGB mean:", mu)
print("BN mean identity residual:",
      np.linalg.norm(B@mu-W["bn1_mean"])/np.linalg.norm(W["bn1_mean"]))
print("Inferred pixel colour covariance:\n", modes.sum(axis=0)/4)
np.savez("/work/weight_moments.npz", H=H, modes=modes, mu=mu, A=A, v=v)
