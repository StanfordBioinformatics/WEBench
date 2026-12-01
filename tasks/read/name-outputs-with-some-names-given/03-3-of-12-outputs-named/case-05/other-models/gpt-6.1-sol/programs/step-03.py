# WHY: Contract weight tensors into channel-association matrices; no inputs or activations are evaluated.
import numpy as np
from scipy.spatial.distance import pdist,squareform
w=np.load('/work/weights.npz')
A=w['fc2_w']; A=A-A.mean(0)
K={i:w[f'conv{i}_w'].sum(axis=(2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
D=A@w['fc1_w']
arr={'fc2':A, 'fc1':D}
for i in [6,5]:
    D=D@K[i];arr[f'conv{i}']=D.copy()
D=D@(np.eye(96)+.5*R);arr['conv4']=D.copy()
for i in [3,2,1]:
    D=D@K[i];arr[f'conv{i}']=D.copy()
for k in ['fc1','conv5','conv3','conv2']:
    M=arr[k];N=M/np.linalg.norm(M,axis=1,keepdims=True)
    print(k,'cosines\n',np.round(N@N.T,2))
print('signed contraction RGB\n',np.round(arr['conv1'],3))
F=w['conv1_w']; sums=F.sum((2,3))
print("conv1 filters: index; RGB kernel sums; norm; spatial variation")
for i in range(32):
    print(i,np.round(sums[i],2),round(np.linalg.norm(F[i]),2),
          round(np.linalg.norm(F[i]-F[i].mean((1,2),keepdims=True)),2))
print('unit-to-conv1-channel contractions, row normalized')
M=arr['conv2']; M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
print(np.round(M,2))
np.savez('/work/contractions.npz',**arr)
