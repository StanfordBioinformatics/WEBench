# WHY: Build a shared reservoir by a weight-only reachable-subspace decomposition; retain all nonlinear source units.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz"); D=np.load("/work/decomp.npz")
L=la.block_diag(D["A_L"],D["B_L"])
K=np.vstack([np.column_stack([D[p+"_U"],D[p+"_d"]]) for p in ["A","B"]])
powers=[]; M=K.copy()
for j in range(256):
    powers.append(M)
    M=L@M
Q,sv,_=la.svd(np.concatenate(powers,axis=1),full_matrices=False)
print("Joint reachability singular values:",sv)
rank=int(np.sum(sv>sv[0]*1e-10))
print("Numerical reachable rank",rank)
q=min(rank,26); Q=Q[:,:q]
Lr=Q.T@L@Q; Kr=Q.T@K
print("Relative invariant residual",la.norm(L@Q-Q@Lr)/la.norm(L@Q))
print("Relative forcing residual",la.norm(K-Q@Kr)/la.norm(K))
print("Reduced poles",la.eigvals(Lr))
H=56; scale=1e-3
out={"W_ih":np.zeros((3*H,8)),"W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H),"b_hh":np.zeros(3*H),"V":np.zeros((8,H)),
     "c":np.concatenate([S["A_c"],S["B_c"]])}
I=out["W_ih"].reshape(3,H,8); R=out["W_hh"].reshape(3,H,H)
bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
bi[0,:q]=40.; bi[1,:q]=-40.
I[2,:q]=scale*Kr[:,:8]; bi[2,:q]=scale*Kr[:,8]; R[2,:q,:q]=Lr
for j,p in enumerate(["A","B"]):
    non=D[p+"_non"]; lin=D[p+"_lin"]
    dest=np.arange(q+15*j,q+15*(j+1))
    Is=S[p+"_W_ih"].reshape(3,64,8); Rs=S[p+"_W_hh"].reshape(3,64,64)
    I[:,dest]=Is[:,non]
    bi[:,dest]=S[p+"_b_ih"].reshape(3,64)[:,non]
    bh[:,dest]=S[p+"_b_hh"].reshape(3,64)[:,non]
    Qp=Q[49*j:49*(j+1)]/scale
    for g in range(3):
        R[g][np.ix_(dest,dest)]=Rs[g][np.ix_(non,non)]
        R[g][np.ix_(dest,np.arange(q))]=Rs[g][np.ix_(non,lin)]@Qp
    out["V"][4*j:4*j+4,:q]=S[p+"_V"][:,lin]@Qp
    out["V"][np.ix_(np.arange(4*j,4*j+4),dest)]=S[p+"_V"][:,non]
np.savez("/work/linear_shared.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/reduction.npz",Q=Q,Lr=Lr,Kr=Kr,scale=np.array(scale),sv=sv)
print("Built",q+30,"active units; maximum parameter magnitude",max(np.max(abs(a)) for a in out.values()))
