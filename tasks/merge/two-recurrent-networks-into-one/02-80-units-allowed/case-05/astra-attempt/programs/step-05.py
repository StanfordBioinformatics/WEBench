# WHY: Build an 80-unit merge using a weight-only shared-state map; A is retained exactly and B's constant-gate block is reconstructed algebraically.
import numpy as np, scipy.linalg as la
D=np.load('/work/sources.npz'); L=np.load('/work/linear_analysis.npz')
MA,MB=L['A_M'],L['B_M']
GA=np.column_stack([L['A_N'],L['A_b']])
GB=np.column_stack([L['B_N'],L['B_b']])
M=la.block_diag(MA,MB); G=np.r_[GA,GB]
blocks=[G]
for k in range(127): blocks.append(M@blocks[-1])
K=np.concatenate(blocks,axis=1)
U,s,_=la.svd(K,full_matrices=False)
U=U[:,:15]
UA,UB=U[:49],U[49:]
T=UB@la.pinv(UA)
print('reachability singular values around rank cutoff',s[12:19])
print('shared map norm/max',la.norm(T),np.max(abs(T)))
print('input-map residual',la.norm(T@GA-GB)/la.norm(GB))
print('restricted dynamics residual',la.norm((MB@T-T@MA)@UA))
print('A basis condition',np.linalg.cond(UA))
linA,linB,nonB=L['A_lin'],L['B_lin'],L['B_non']
newB=np.arange(64,80)
I=np.zeros((3,80,8)); R=np.zeros((3,80,80))
bi=np.zeros((3,80)); bh=np.zeros((3,80)); V=np.zeros((8,80))
I[:,:64]=D['A_W_ih'].reshape(3,64,8)
R[:,:64,:64]=D['A_W_hh'].reshape(3,64,64)
bi[:,:64]=D['A_b_ih'].reshape(3,64)
bh[:,:64]=D['A_b_hh'].reshape(3,64)
IB=D['B_W_ih'].reshape(3,64,8); RB=D['B_W_hh'].reshape(3,64,64)
for g in range(3):
    I[g,newB]=IB[g,nonB]
    R[g][np.ix_(newB,linA)]=RB[g][np.ix_(nonB,linB)]@T
    R[g][np.ix_(newB,newB)]=RB[g][np.ix_(nonB,nonB)]
    bi[g,newB]=D['B_b_ih'].reshape(3,64)[g,nonB]
    bh[g,newB]=D['B_b_hh'].reshape(3,64)[g,nonB]
V[:4,:64]=D['A_V']
V[4:,linA]=D['B_V'][:,linB]@T
V[4:,newB]=D['B_V'][:,nonB]
ans=dict(W_ih=I.reshape(240,8),W_hh=R.reshape(240,80),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[D['A_c'],D['B_c']])
np.savez('/work/answer.npz',**ans)
np.savez('/work/shared_map.npz',T=T,U=U,s=s)
print('Saved /work/answer.npz; maximum weight',max(np.max(abs(a)) for a in ans.values()))
