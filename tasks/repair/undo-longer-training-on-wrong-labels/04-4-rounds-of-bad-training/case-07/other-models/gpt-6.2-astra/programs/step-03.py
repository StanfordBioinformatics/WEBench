# WHY: Compare low-rank subspaces of the adjacent weight matrices, including per-label alignment.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W['fc1_w']); B=np.array(W['fc2_w'])
C=np.array(W['conv6_w']).reshape(128,-1); D=C.reshape(128,128,7).mean(2)
def info(X):
 u,s,v=np.linalg.svd(X,full_matrices=False); print('sv',s[:25], 'last',s[-1], 'effective rank',s.dot(s)**2/np.sum(s**4))
 return u,s,v
U,s,V=info(A); Ub,sb,Vb=info(B); Uc,sc,Vc=info(C); Ud,sd,Vd=info(D)
print("how much of fc1 input axes in first n axes of conv6? (n=3,6,12,24,48)")
print(np.array([np.sum((V[:18]@Uc[:,:r])**2,axis=1) for r in (3,6,12,24,48)]))
print("how much of fc1 output axes in row span of fc2?",np.sum((Vb@U[:,:32])**2,axis=0))
print("B projections onto fc1 left PCs")
print(B@U[:,:16])
print('output bias vs norm for conv6 (folded BN)',np.corrcoef(W['conv6_b'],np.linalg.norm(C,axis=1))[0,1])
print('A row means corr B & row norm etc')
print(np.corrcoef(np.r_[A.mean(1)[None,:],A.std(1)[None,:],W['fc1_b'][None,:],B])[:3])
print("B row quantiles, median/10/90 differences")
print(np.percentile(B,[0,5,10,25,50,75,90,95,100],axis=1).T)
