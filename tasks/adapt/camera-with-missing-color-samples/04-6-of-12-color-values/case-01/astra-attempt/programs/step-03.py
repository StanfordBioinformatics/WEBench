# WHY: Construct a covariance-based camera inverse using only supplied weights,
# and quantify its lost variance without evaluating any network on images.
import numpy as np

S = dict(np.load("/work/source_arrays.npz"))
D = dict(np.load("/work/moment_analysis.npz"))
K = S["conv1_w"].reshape(96,12)
v, m = S["bn1_var"], S["bn1_mean"]
B, active = D["B"], D["active"]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
A = np.array([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs]).T
coeff = np.linalg.lstsq(A, v, rcond=None)[0]
C = np.zeros((12,12))
for c,(i,j) in zip(coeff,pairs):
    C[i,j]=C[j,i]=c
mu = np.linalg.lstsq(K, m, rcond=None)[0]
P = np.linalg.solve(B@C@B.T, B@C).T
E = C-P@B@C
E=(E+E.T)/2
loss = np.einsum("oi,ij,oj->o",K,E,K)
kept = v-loss

np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Full mean residual max:",np.max(np.abs(K@mu-m)))
print("Recovered RGB means by site:\n",((mu+2)/4).reshape(3,2,2))
print("Covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Observed covariance condition:",np.linalg.cond(B@C@B.T))
print("Data-consistency error ||B P-I||:",np.linalg.norm(B@P-np.eye(6)))
print("Conditional RGB error std (pixel units):\n",(np.sqrt(np.diag(E))/4).reshape(3,2,2))
print("Total patch variance lost:",np.trace(E)/np.trace(C))
print("Conv1 variance lost (weighted aggregate):",np.sum(loss)/np.sum(v))
print("Per-filter lost fraction quantiles:",
      np.quantile(loss/v,[0,.1,.25,.5,.75,.9,1]))
print("Gamma-weighted lost normalized variance:",np.mean(S["bn1_g"]**2*loss/(v+1e-5)))
ix=np.argsort(loss/v)[::-1][:20]
print("Largest relative losses: channel, loss fraction, gamma, beta, source variance")
print(np.stack([ix,(loss/v)[ix],S["bn1_g"][ix],S["bn1_b"][ix],v[ix]],axis=1))
print("Inverse coefficient max:",np.max(np.abs(P)))

np.savez("/work/camera_inverse.npz", C=C, mu=mu, B=B, active=active,
         P=P, E=E, loss=loss, kept=kept)
