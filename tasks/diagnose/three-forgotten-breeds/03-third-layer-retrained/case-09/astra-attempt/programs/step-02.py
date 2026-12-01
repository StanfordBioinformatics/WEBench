# WHY: Measure conv3's channel structure and class-aligned weight contractions.
import numpy as np
w=np.load('/work/weights.npz')
names=["Basset","Beagle","Bengal","Bombay","British","Chihuahua","Egyptian","Pointer","Pyrenees","Persian","Pomeranian","Pug","Ragdoll","Russian","Shiba","Siamese"]
A={}
for i in [1,2,3,5,6]:
    A[i]=w[f'conv{i}_w'].sum((2,3))
A[4]=np.zeros((96,96))
for g in range(4):
    A[4][g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
F=w['fc2_w']-w['fc2_w'].mean(0)
P=F@w['fc1_w']@A[6]@A[5]
for gain in [0.,.5,1.,2.]:
    D=P@(np.eye(96)+gain*A[4])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    C=w['conv3_w'].reshape(96,-1)
    stats=np.stack([C.mean(1),np.linalg.norm(C,axis=1),w['conv3_b'],np.linalg.norm(A[3],axis=1)],axis=1)
    S=D@stats
    print("residual gain",gain)
    print("classes: mean-w, norm-w, bias, norm-DC")
    for j in range(16): print(j,names[j],np.round(S[j],3))
    np.save('/work/path_'+str(gain)+'.npy',D)
C=w['conv3_w'].reshape(96,-1)
u,s,v=np.linalg.svd(C,full_matrices=False)
print("conv3 singular",np.round(s[:25],3))
print("DC singular",np.round(np.linalg.svd(A[3],compute_uv=False)[:25],3))
print("conv3 channel stats [index,mean,std,bias]")
print(np.round(np.stack([np.arange(96),C.mean(1),C.std(1),w['conv3_b']],1),3))
np.savez('/work/algebra.npz',**{f'A{k}':v for k,v in A.items()},F=F)
