# WHY: Encode the weight-derived joint repair and audit its rank, numerical accuracy, and preserved class contrasts.
import numpy as np
z=np.load('/work/joint_design.npz')
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-float(z['ka'])*z['qr']
V1[:128,0]=1.
V1[128,0]=float(z['bias_ratio'])
U2[:,0]=-z['t']
V2[:128,0]=z['delta']
V2[128,0]=float(z['delta_bias'])
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
An=A+U1@V1.T; Bn=B+U2@V2.T
targetA=np.column_stack([z['A'],z['b']])
targetB=np.column_stack([z['B'],z['bb']])
print("factorization errors",np.max(np.abs(An-targetA)),np.max(np.abs(Bn-targetB)))
print("edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("finite",all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))
print("submitted numbers",sum(x.size for x in [U1,V1,U2,V2]))
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
print("maximum group-mean change in fc2",
      max(np.max(np.abs(Bn[g].mean(0)-B[g].mean(0))) for g in groups))
lost=[1,3,4,6,7,8,9,10,11]; sinks=[0,2,5]
print("lost pairwise contrast preservation",
      max(np.max(np.abs((Bn[i]-Bn[j])-(B[i]-B[j]))) for i in lost for j in lost))
print("sink pairwise contrast preservation",
      max(np.max(np.abs((Bn[i]-Bn[j])-(B[i]-B[j]))) for i in sinks for j in sinks))
# Higher-order statistics of weights only; no activation or input evaluation.
dnew=Bn[sinks,:128].mean(0)-Bn[lost,:128].mean(0)
a=An[:,:128].mean(1)
R=np.load('/work/contrast_bases.npz')['R']
features=np.stack([a,a*a,np.linalg.norm(An[:,:128],axis=1),An[:,128]],axis=0)
print("status correlations with incoming-weight mean, its square, norm, bias",
      np.corrcoef(np.vstack([dnew,features]))[0,1:])
print("reference correlations for surviving contrasts",
      np.corrcoef(np.vstack([R@Bn[:,:128],features]))[:6,6:])
print("file written: /work/answer.npz")
