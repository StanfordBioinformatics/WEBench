# WHY: Construct a shared linear-memory realization using only weight-derived Krylov subspaces.
import numpy as np
from scipy.linalg import block_diag, svd
D=np.load("/work/sources.npz"); B=np.load("/work/linear_blocks.npz")
L=block_diag(B["A_L"],B["B_L"])
U=np.vstack([B["A_U"],B["B_U"]]); d=np.r_[B["A_d"],B["B_d"]]
J=np.column_stack([U,d])
K=np.concatenate([np.linalg.matrix_power(L,k)@J for k in range(96)],axis=1)
Q,s,_=svd(K,full_matrices=False)
print("Joint controllability singular values:",s)
Q=Q[:,:15]
F=Q.T@L@Q; G=Q.T@U; b=Q.T@d
print("Relative input residual",np.linalg.norm(U-Q@G)/np.linalg.norm(U))
print("Relative bias residual",np.linalg.norm(d-Q@b)/np.linalg.norm(d))
print("Relative invariance residual",np.linalg.norm(L@Q-Q@F)/np.linalg.norm(L@Q))
H=48; scale=0.01
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
M=np.zeros((128,H))
M[B["A_lin"],:15]=Q[:49]/scale
M[64+B["B_lin"],:15]=Q[49:]/scale
start=15
for p,off,out in [("A",0,0),("B",64,4)]:
    non=B[p+"_non"]
    M[off+non,start+np.arange(len(non))]=1
    start+=len(non)
wi[2,:15]=scale*G
wh[2,:15,:15]=F
bi[0,:15]=40
bi[1,:15]=-40
bi[2,:15]=scale*b
start=15
for p,off,out in [("A",0,0),("B",64,4)]:
    non=B[p+"_non"]; idx=np.arange(start,start+len(non))
    wi[:,idx]=D[p+"_W_ih"].reshape(3,64,8)[:,non]
    wh[:,idx]=D[p+"_W_hh"].reshape(3,64,64)[:,non]@M[off:off+64]
    bi[:,idx]=D[p+"_b_ih"].reshape(3,64)[:,non]
    bh[:,idx]=D[p+"_b_hh"].reshape(3,64)[:,non]
    V[out:out+4]=D[p+"_V"]@M[off:off+64]
    start+=len(non)
ans=dict(W_ih=wi.reshape(144,8),W_hh=wh.reshape(144,48),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[D["A_c"],D["B_c"]])
np.savez("/work/shared_linear.npz",**ans)
np.savez("/work/answer.npz",**ans)
np.savez("/work/shared_design.npz",Q=Q,F=F,G=G,b=b,M=M,scale=scale)
print("Saved shared_linear.npz; max parameter",max(np.max(np.abs(a)) for a in ans.values()))
