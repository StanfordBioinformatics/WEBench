# WHY: Construct a 78-active-unit merge using a weight-only common-subspace map; no activation data or behavioral fitting.
import numpy as np
import scipy.linalg as la
d = dict(np.load("/work/linear_analysis.npz"))
LA, LB = d["A_L"], d["B_L"]
DA, DB = d["A_D"], d["B_D"]
L = la.block_diag(LA, LB)
D = np.vstack([DA,DB])
blocks = []
v = D.copy()
for k in range(160):
    blocks.append(v)
    v = L @ v
K = np.hstack(blocks)
U,s,_ = la.svd(K,full_matrices=False)
print("Reachability singular values:",s)
rank = int(np.sum(s > s[0]*1e-6))
print("Weight-derived rank:",rank)
Q = U[:,:rank]
QA,QB = Q[:50],Q[50:]
T = QB @ la.pinv(QA)
print("Mapping norm",la.norm(T,2))
print("Input map residual",la.norm(T@DA-DB)/la.norm(DB))
print("Restricted transition residual",la.norm((T@LA-LB@T)@QA))
print("Reachable-subspace residual",la.norm(L@Q-Q@(Q.T@L@Q)))
print("Map residual on Krylov operators",la.norm(T@K[:50]-K[50:])/la.norm(K[50:]))
np.savez("/work/common_subspace.npz",Q=Q,T=T,s=s)

H=80
ans = dict(W_ih=np.zeros((3*H,8)), W_hh=np.zeros((3*H,H)),
           b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
           V=np.zeros((8,H)),c=np.r_[W["A_c"],W["B_c"]])
# Source A remains an exact isolated subsystem.
for g in range(3):
    ans["W_ih"][g*H:g*H+64] = W["A_W_ih"][g*64:(g+1)*64]
    ans["W_hh"][g*H:g*H+64,:64] = W["A_W_hh"][g*64:(g+1)*64]
    ans["b_ih"][g*H:g*H+64] = W["A_b_ih"][g*64:(g+1)*64]
    ans["b_hh"][g*H:g*H+64] = W["A_b_hh"][g*64:(g+1)*64]
ans["V"][:4,:64] = W["A_V"]
# M decodes the approximated complete B state from the merged state.
M=np.zeros((64,H))
M[np.ix_(d["B_lin"],d["A_lin"])] = T
M[d["B_nl"],64+np.arange(14)] = 1
for g in range(3):
    oldrows = g*64+d["B_nl"]
    newrows = g*H+64+np.arange(14)
    ans["W_ih"][newrows] = W["B_W_ih"][oldrows]
    ans["W_hh"][newrows] = W["B_W_hh"][oldrows] @ M
    ans["b_ih"][newrows] = W["B_b_ih"][oldrows]
    ans["b_hh"][newrows] = W["B_b_hh"][oldrows]
ans["V"][4:] = W["B_V"] @ M
np.savez("/work/answer.npz",**ans)
print("Saved answer; maximum parameter magnitude:",max(np.max(np.abs(a)) for a in ans.values()))
