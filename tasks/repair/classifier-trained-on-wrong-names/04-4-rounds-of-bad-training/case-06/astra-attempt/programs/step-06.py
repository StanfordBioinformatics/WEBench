# WHY: Build an analytic weight-only repair and report algebraic invariants, not behavioral scores.
import numpy as np
W=np.load('/work/source_weights.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
Q=np.load('/work/head_analysis.npz')['Q']
S=Q[3:6].T
# Shared outgoing directions: coordinate-wide drift and the class-average weight.
Z=np.column_stack([np.ones(129),B.mean(0)])
N=np.linalg.qr(Z,mode='reduced')[0]
dB=-S@(S.T@B@N)@N.T
Br=B+dB
# Correct the incoming dc drift aligned with the repaired fault contrasts.
# Including biases treats them as weights on an extra constant coordinate.
D=S.T@Br
coef=np.linalg.lstsq(D.T,A.mean(1),rcond=None)[0]
r=D.T@coef
dA=-np.outer(r,np.ones(129))
Ar=A+dA
U1=np.zeros((128,12)); V1=np.zeros((129,12))
U1[:,0]=-r; V1[:,0]=1.
U2=np.eye(12); V2=dB.T.copy()
np.savez('/work/conservative.npz',U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/conservative_design.npz',A=Ar,B=Br,dA=dA,dB=dB,S=S,N=N,r=r)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Edit norms",np.linalg.norm(dA),np.linalg.norm(dB))
print("Edit singular values fc1",np.linalg.svd(dA,compute_uv=False)[:5])
print("Edit singular values fc2",np.linalg.svd(dB,compute_uv=False))
print("fc2 bias original/repaired",np.column_stack([B[:,-1],Br[:,-1]]))
print("fc2 row mean original/repaired",np.column_stack([B[:,:128].mean(1),Br[:,:128].mean(1)]))
print("fc1 corrected rowmean quantiles",np.quantile(Ar[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias edit range",dA[:,-1].min(),dA[:,-1].max())
print("source-source and group-average invariance error",
      np.max(np.abs(Q[[0,1,2,6,7,8,9,10,11]]@dB)))
print("fc2 fault contrast nuisance residual",np.linalg.norm(S.T@Br@N))
print("fc1 fault contrast dc residual",np.linalg.norm(D@Ar.mean(1)))
print("fc2 removed sink contrast shift ranges (min, median, max)")
print(np.quantile(-S.T@dB,[0,.5,1],axis=1).T)
