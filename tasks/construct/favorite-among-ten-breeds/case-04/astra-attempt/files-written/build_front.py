
import numpy as np
from weight_design import *
W=np.load('/work/source_weights.npz'); M=np.load('/work/channel_gauges.npz')
S=W['subset'].astype(int)
head=W['fc2_w'][S]-W['fc2_w'][S].mean(0)
importance={6:(W['fc1_w']**2).T@((head*head).sum(0))}
for l in [6,5,4,3,2]:
    K=W[f'conv{l}_w']
    if l==4:
        K=expand_group(K); K[:,:,1,1]+=np.eye(96)
    importance[l-1]=np.einsum('oiyx,o->i',K*K,importance[l])
    importance[l-1]/=importance[l-1].mean()
old=[(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]]
new=[(y,x) for y in [-1,0,1] for x in [-1,0,1]]
rgb=.88*np.ones((3,3))+.12*np.eye(3)
K,db,Csp,pr=project_kernel(W['conv1_w'],old,new,rgb,gaincap=1.3)
k1,b1,D1,C1,st1=merge_refined(K.reshape(32,3,3,3),W['conv1_b'],M['m1'],
                      16,np.kron(rgb,Csp),importance[1])
delta1=M['m1']-D1.sum(1)
K=np.einsum('oiyx,ir->oryx',W['conv2_w'],D1)
b=W['conv2_b']+valid_sum(W['conv2_w'],32)@delta1
old=[(y,x) for y in [-2,-1,0,1,2] for x in [-1,0,1]]
K,db,Csp,pr=project_kernel(K,old,new,C1,np.ones(16),1.35)
k2,b2,D2,C2,st2=merge_refined(K.reshape(64,16,3,3),b+db,M['m2'],32,
                      np.kron(C1,Csp),importance[2],input_center=conv_center(16,3,3,32,2))
delta2=M['m2']-D2.sum(1)
K0=np.einsum('oiyx,ir->oryx',W['conv3_w'],D2)
K=np.zeros((96,32,6,6))
for y in range(3):
    for x in range(3):
        for dy in range(2):
            for dx in range(2):
                K[:,:,2*y+dy,2*x+dx]+=.25*K0[:,:,y,x]
b=W['conv3_b']+valid_sum(W['conv3_w'],16,2)@delta2
old=[(y,x) for y in [-2,-1,0,1,2,3] for x in [-2,-1,0,1,2,3]]
K,db,Csp,pr=project_kernel(K,old,new,C2,np.ones(32),1.6)
k3,b3,D3,C3,st3=merge_refined(K.reshape(96,32,3,3),b+db+.85*M['m3'],M['m3'],48,
                      np.kron(C2,Csp),importance[3],input_center=conv_center(32,3,3,16,2))
# The pooled units have a less strongly rectified coefficient-space geometry.
PG=k3.reshape(48,-1)@np.kron(C2,Csp)@k3.reshape(48,-1).T
R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-12))
C3=.85*R+.15*R*R+1e-5*np.eye(48)
delta3=M['m3']-D3.sum(1)
np.savez('/work/front.npz',c1_w=k1,c1_b=b1,c2_w=k2,c2_b=b2,c3_w=k3,c3_b=b3,
         D1=D1,D2=D2,D3=D3,delta1=delta1,delta2=delta2,delta3=delta3,
         C1=C1,C2=C2,C3=C3,**{f'imp{i}':v for i,v in importance.items()})
print('front merge errors',[st['relative_error'] for st in [st1,st2,st3]])
