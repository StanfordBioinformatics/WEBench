# WHY: Use least squares between weight tensors to measure alignment with the stated relabelling contrasts.
import numpy as np
D=np.load('/work/weights.npz'); A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=160)
Bc=B-B.mean(1,keepdims=True)
qd=Bc[[4,8,11]].mean(0)-Bc[3]
qc=Bc[[0,5,6]].mean(0)-Bc[9]
q=qd+qc
F=np.stack([qd,qc],axis=1)
print('contrasts std and correlation',F.std(0),np.corrcoef(F.T))
print('Amean regression on two contrasts',np.linalg.lstsq(F,A.mean(1),rcond=None)[0])
print('Abias regression on two contrasts',np.linalg.lstsq(F,a,rcond=None)[0])
print('Amean R2',1-np.linalg.norm(A.mean(1)-F@np.linalg.lstsq(F,A.mean(1),rcond=None)[0])**2/np.linalg.norm(A.mean(1)-A.mean())**2)
print('Amean regression on all centered output rows',np.linalg.lstsq(Bc.T,A.mean(1),rcond=None)[0])
print('Abias regression on all centered output rows',np.linalg.lstsq(Bc.T,a,rcond=None)[0])
print('q corr with Amean, bias',np.corrcoef(np.stack([q,A.mean(1),a])))
print('q versus fc1 projections on bias/attention/kernel norm directions')
for name,v in [('ones',np.ones(128)),('attn',D['attn_q']),('b6',D['conv6_b']),('norm6',np.linalg.norm(D['conv6_w'].reshape(128,-1),axis=1))]:
 v=v/np.linalg.norm(v)
 print(name,'corr',np.corrcoef(np.r_[F.T,(A@v)[None,:]])[:2,2], 'coef',np.linalg.lstsq(F,A@v,rcond=None)[0])
R=np.linalg.lstsq(F,A,rcond=None)[0]
print('Q->fc1 right directions means/std/norms',np.c_[R.mean(1),R.std(1),np.linalg.norm(R,axis=1)])
print('Q->fc1 right directions correlation with ones/attn/bias/kernel norm')
print(np.corrcoef(np.r_[R,D['attn_q'][None,:],D['conv6_b'][None,:],np.linalg.norm(D['conv6_w'].reshape(128,-1),axis=1)[None,:]]))
# Cross-layer alignments after removing the constant input direction.
Ac=A-A.mean(1,keepdims=True)
P=Bc@Ac
print('class fc2*centered fc1 norms',np.linalg.norm(P,axis=1))
print('class fc2*centered fc1 row means',P.mean(1))
print('class fc2*fc1 row means', (Bc@A).mean(1))
# Compare FC1 column structure to fixed-trunk channel statistics.
print('A column mean correlations with attn, b6, norm6',np.corrcoef(np.stack([A.mean(0),D['attn_q'],D['conv6_b'],np.linalg.norm(D['conv6_w'].reshape(128,-1),axis=1)])))
