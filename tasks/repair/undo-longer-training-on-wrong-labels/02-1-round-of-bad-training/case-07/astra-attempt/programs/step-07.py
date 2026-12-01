# WHY: Assess possible class-contrast attenuation using only Gram matrices of the head weights.
import numpy as np
from itertools import combinations
D=np.load('/work/weights.npz'); A=D['fc1_w']; B=D['fc2_w']
Ac=A-A.mean(1,keepdims=True)
G=B-B.mean(1,keepdims=True); G-=G.mean(0,keepdims=True)
N=[1,2,7,10]
def measure(i,j):
 q=G[i]-G[j]; q=q/np.linalg.norm(q)
 return np.array([np.dot((G[i]-G[j]),(G[i]-G[j])),np.linalg.norm(G@q)**2,np.linalg.norm(q@Ac)**2])
PN=list(combinations(N,2)); PA=list(combinations([3,4,8,11],2))+list(combinations([0,5,6,9],2))
Z=np.array([measure(i,j) for i,j in PN])
F=np.array([measure(i,j) for i,j in PA])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('controls [pair, B-diff squared, B directional Gram, A directional Gram]')
for pair,row in zip(PN,Z): print(pair,row)
print('affected')
for pair,row in zip(PA,F): print(pair,row)
for col,name in [(0,'difference norm'),(1,'B directional Gram')]:
 coef=np.linalg.lstsq(np.c_[np.ones(len(Z)),Z[:,col]],Z[:,2],rcond=None)[0]
 pred=coef[0]+coef[1]*F[:,col]
 print('control relation',name,coef,'RMS residual',np.std(Z[:,2]-(coef[0]+coef[1]*Z[:,col])))
 print('affected predicted-minus-current',pred-F[:,2], 'mean',np.mean(pred-F[:,2]))
 print('implied directional scale',np.sqrt(np.maximum(pred,0)/F[:,2]))
# Lost within-group contrast subspace, independent of any input or activation.
P=np.zeros((12,12))
for inds in [[3,4,8,11],[0,5,6,9]]:
 P[np.ix_(inds,inds)]=np.eye(4)-np.ones((4,4))/4
u,s,v=np.linalg.svd(P@G,full_matrices=False)
Q=v[:6].T
print('contrast singular values',s[:6])
print('FC1 Frobenius norm in contrast subspace',np.linalg.norm(Q.T@Ac))
print('10% contrast expansion norm',.1*np.linalg.norm(Q.T@Ac))
print('contrast common-shift basis overlap',np.linalg.norm(Q.T@np.ones(128))/np.sqrt(128))
