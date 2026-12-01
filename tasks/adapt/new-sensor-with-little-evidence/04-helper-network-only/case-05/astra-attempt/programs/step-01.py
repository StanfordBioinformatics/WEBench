# WHY: Inspect supplied normalization statistics and coordinate pairs; no network is evaluated.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
P = np.array(W["P"])
Q = np.array(W["aux_P"])
C = np.linalg.solve(P, np.linalg.solve(P, np.eye(12))).astype(np.float64)
D = np.linalg.solve(Q, np.linalg.solve(Q, np.eye(12))).astype(np.float64)
C = (C+C.T)/2
D = (D+D.T)/2
planes = np.asarray(W["planes"], dtype=int)
np.set_printoptions(precision=6, suppress=True)
print("planes:", planes)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, pair in enumerate(planes):
    S = C[np.ix_(pair, pair)]
    T = D[np.ix_(pair, pair)]
    ev, U = np.linalg.eigh(S)
    fv, V = np.linalg.eigh(T)
    theta = np.arctan2(V[1,-1], V[0,-1])-np.arctan2(U[1,-1], U[0,-1])
    theta = (theta + np.pi/2) % np.pi - np.pi/2
    print(f"pair {b}: eig {ev} -> {fv}, gain={np.sqrt(np.trace(T)/np.trace(S)):.7f}, angle(deg)={np.degrees(theta):.5f}")
    print("  blocks:", S, T)
print("source covariance:", C)
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=W["mu"], aux_mu=W["aux_mu"])
np.savez("/work/source_arrays.npz", **{k: np.array(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
