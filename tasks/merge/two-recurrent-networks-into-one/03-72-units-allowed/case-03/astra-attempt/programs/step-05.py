# WHY: Test joint linear reachability and derive input-domain bounds using matrix products, not network execution.
import numpy as np
import scipy.linalg as la
S=np.load("/work/linear_analysis.npz")
D=np.load("/work/sources.npz")
M=la.block_diag(S["A_M"],S["B_M"])
U=np.vstack([S["A_U"],S["B_U"]])
d=np.r_[S["A_d"],S["B_d"]]
G=np.column_stack([U,d])
P=la.solve_discrete_lyapunov(M,G@G.T)
e,Q=la.eigh((P+P.T)/2)
Q=Q[:,::-1];e=e[::-1]
print("Joint reachability eigenvalues:",e)
for k in [16,20,24,32,44]:
    R=Q[:,:k]; Mr=R.T@M@R
    print("rank",k,"input residual",la.norm(G-R@(R.T@G)),
          "invariance residual",la.norm(M@R-R@Mr),
          "spectral radius",max(abs(la.eigvals(Mr))))
print("largest joint transition singular value",la.norm(M,2))
for p in ["A","B"]:
    L=S[p+"_L"]; m=S[p+"_M"]; u=S[p+"_U"]; dd=S[p+"_d"]
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64);bh=D[p+"_b_hh"].reshape(3,64)
    K=S[p+"_r"][:,None]*wh[2][np.ix_(L,L)]
    bb=bi[2,L]+S[p+"_r"]*bh[2,L]
    state_bound=np.zeros(50)
    cand_bound=np.sum(abs(wi[2,L]),axis=1)
    power_u=u.copy()
    bias_state=np.zeros(50)
    bias_max=np.zeros(50)
    for t in range(256):
        state_bound+=np.sum(abs(power_u),axis=1)
        if t<255:
            cand_bound+=np.sum(abs(K@power_u),axis=1)
        bias_max=np.maximum(bias_max,abs(bb+K@bias_state))
        bias_state=m@bias_state+dd
        power_u=m@power_u
    print(p,"linearized state input-bound max",state_bound.max(),
          "candidate preactivation bound quantiles",np.quantile(cand_bound+bias_max,[0,.5,.9,1]))
np.savez("/work/joint_linear.npz",M=M,U=U,d=d,R=Q[:,:16],e=e)
