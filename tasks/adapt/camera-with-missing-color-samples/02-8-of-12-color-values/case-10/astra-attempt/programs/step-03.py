# WHY: Analyze camera nullspaces and local smooth-chroma reconstruction using only camera matrices and weights.
import numpy as np
from scipy.linalg import block_diag
R = np.asarray(W["cam_resp"])
# Site-major patch order: (00 RGB, 01 RGB, 10 RGB, 11 RGB).
A = block_diag(*[r[:2] for r in R.reshape(4,3,3)])
P = np.linalg.pinv(A)
N = np.zeros((12,4))
for s,r in enumerate(R.reshape(4,3,3)):
    _,_,vh = np.linalg.svd(r[:2], full_matrices=True)
    N[3*s:3*s+3,s] = vh[-1]
L = np.array([[2,-1,-1,0],[-1,2,0,-1],[-1,0,2,-1],[0,-1,-1,2]], dtype=float)
Pc = np.eye(3)-np.ones((3,3))/3
Pl = np.ones((3,3))/3
C = np.asarray(W["conv1_w"]).transpose(0,2,3,1).reshape(96,12)
G = np.kron(np.eye(4), np.ones((3,1)))
D = np.kron(np.ones((4,1)), np.eye(3))
np.set_printoptions(precision=5, suppress=True)
print("site null vectors (columns):\n", N.reshape(4,3,4).sum(axis=0))
print("camera singular values", np.linalg.svd(A,compute_uv=False))
for tau in [0., 1/28., 0.1, 1.]:
    Q = np.kron(L, Pc+tau*Pl)
    T = N.T@Q@N
    B = (np.eye(12)-N@np.linalg.solve(T,N.T@Q))@P
    E = B@A-np.eye(12)
    print("\ntau", tau,
          "null penalty condition", np.linalg.cond(T),
          "reconstruction norm", np.linalg.norm(B,2))
    print("measurement preservation", np.max(np.abs(A@B-np.eye(8))))
    print("constant RGB error", np.max(np.abs(E@D)),
          "arbitrary grayscale error", np.max(np.abs(E@G)))
    print("conv1 discarded-map norm", np.linalg.norm(C@E),
          "relative", np.linalg.norm(C@E)/np.linalg.norm(C))
