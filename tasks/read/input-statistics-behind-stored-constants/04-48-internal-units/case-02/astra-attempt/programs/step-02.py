# WHY: Examine weight geometry and verify the analytic univariate Gaussian moments.
import numpy as np
from scipy.special import ndtr
A = W["W1"]
norms = np.linalg.norm(A,axis=1)
U = A / norms[:,None]
print("row norms", norms)
print("W1 rounded:\n", np.round(A,5))
print("direction Gram rounded:\n", np.round(U@U.T,3))
g, b = W["g1"], W["be1"]
t = b / np.abs(g)
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
eh = np.abs(g)*(phi+t*ndtr(t))
vh = g*g*((1+t*t)*ndtr(t)+t*phi) - eh*eh
print("analytic second-layer mean residual",
      np.max(np.abs(W["W2"]@eh + W["b2"] - W["m2"])))
L = np.load("/work/linear.npz")
pairs = [(i,j) for i in range(12) for j in range(i,12)]
S = np.zeros((12,12))
for q,(i,j) in enumerate(pairs):
    S[i,j] = S[j,i] = L["particular"][q]
print("particular covariance eigenvalues", np.linalg.eigvalsh(S))
print("particular covariance:\n", S)
print("first variance residual", np.max(np.abs(L["D"]@L["particular"]-W["v1"])))
print("hidden marginal variances", vh)
np.savez("/work/weights.npz", **W)
