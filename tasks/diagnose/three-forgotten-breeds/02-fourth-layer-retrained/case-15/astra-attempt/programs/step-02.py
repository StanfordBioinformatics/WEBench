# WHY: Compute weight-only class-path alignments with the modified layer.
import numpy as np
z=np.load('/work/weights.npz')
F=z['fc2_w']-z['fc2_w'].mean(0)
H=z['fc1_w']; V=z['conv6_w'].sum((2,3)); U=z['conv5_w'].sum((2,3))
D=F@H@V@U
C=z['conv4_w']
K=np.zeros((96,96))
for g in range(4):
    K[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)].sum((2,3))
b=z['conv4_b']
dn=np.linalg.norm(D,axis=1)
def cos(v):
    return (D@v)/(dn*np.linalg.norm(v))
print("j  Dnorm   bias-cos  sum-cos   abs-cos  D-K norm  D-(I+K)norm")
for j in range(16):
    print(j,*np.round([dn[j],cos(b)[j],cos(K.sum(1))[j],cos(np.linalg.norm(C.reshape(96,-1),axis=1))[j],
          np.linalg.norm(D[j]@K)/dn[j],np.linalg.norm(D[j]@(np.eye(96)+K))/dn[j]],4))
print("conv4 channel summaries [bias, row-sum, row-norm, spatial-mean energy fraction]")
for g in range(4):
    c=C[g*24:(g+1)*24]
    print("group",g)
    print(np.round(np.stack([b[g*24:(g+1)*24],c.sum((1,2,3)),
                            np.linalg.norm(c.reshape(24,-1),axis=1),
                            9*np.sum(c.mean((2,3))**2,axis=1)/np.sum(c*c,axis=(1,2,3))],axis=1),3))
np.savez('/work/pathstats.npz',D=D,K=K)
