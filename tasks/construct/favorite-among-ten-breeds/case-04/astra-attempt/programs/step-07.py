# WHY: Refine the weight-space normalization and construct algebraically folded
# late-layer kernels. This operates on coefficient tensors only.
import numpy as np, sys
from pathlib import Path
p=Path('/work/weight_design.py')
s=p.read_text().replace('(2*np.pi-1)*(.7*R+.3*R*R)','(np.pi-1)*(.7*R+.3*R*R)')
s=s.replace('F=A@psqrt(G)','root=psqrt(G)\n    F=A@root')
s=s.replace('zf=z@psqrt(G)','zf=z@root').replace('PF=prototypes@psqrt(G)','PF=prototypes@root')
p.write_text(s)
front_code=r'''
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
k1,b1,D1,C1,st1=merge(K.reshape(32,3,3,3),W['conv1_b'],M['m1'],
                      16,np.kron(rgb,Csp),importance[1])
delta1=M['m1']-D1.sum(1)
K=np.einsum('oiyx,ir->oryx',W['conv2_w'],D1)
b=W['conv2_b']+valid_sum(W['conv2_w'],32)@delta1
old=[(y,x) for y in [-2,-1,0,1,2] for x in [-1,0,1]]
K,db,Csp,pr=project_kernel(K,old,new,C1,np.ones(16),1.35)
k2,b2,D2,C2,st2=merge(K.reshape(64,16,3,3),b+db,M['m2'],32,
                      np.kron(C1,Csp),importance[2])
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
k3,b3,D3,C3,st3=merge(K.reshape(96,32,3,3),b+db,M['m3']/1.9,48,
                      np.kron(C2,Csp),importance[3])
D3*=1.3
delta3=M['m3']-D3.sum(1)
np.savez('/work/front.npz',c1_w=k1,c1_b=b1,c2_w=k2,c2_b=b2,c3_w=k3,c3_b=b3,
         D1=D1,D2=D2,D3=D3,delta1=delta1,delta2=delta2,delta3=delta3,
         C1=C1,C2=C2,C3=C3,**{f'imp{i}':v for i,v in importance.items()})
print('front merge errors',[st['relative_error'] for st in [st1,st2,st3]])
'''
Path('/work/build_front.py').write_text(front_code)
sys.path.insert(0,'/work')
exec(compile(front_code,'build_front.py','exec'))
from weight_design import *
F=np.load('/work/front.npz')
D3=F['D3']; C3=F['C3']
R4=expand_group(W['conv4_w'])
R4[:,:,1,1]+=np.eye(96)
R4*=.8
R4=np.einsum('oiyx,ir->oryx',R4,D3)
K54=np.zeros((128,48,3,9))
for x5 in range(7):
    for y4 in range(3):
        for x4 in range(3):
            K54[:,:,y4,x5+x4]+=W['conv5_w'][:,:,0,x5]@R4[:,:,y4,x4]
coords=[(y,x) for y in [-1,0,1] for x in range(-4,5)]
Cs=spatial_metric(coords)
Af=K54.reshape(128,48,27)
AG=np.einsum('oip,ij,pq->ojq',Af,C3,Cs,optimize=True)
G5=AG.reshape(128,-1)@Af.reshape(128,-1).T
tau5=valid_sum(W['conv5_w'],8)@M['m4']+W['conv5_b']
targetscale=np.sqrt(2*np.pi)*np.maximum(M['m5']-.5*tau5,.08)
eq=np.clip(targetscale/np.sqrt(np.maximum(np.diag(G5),1e-12)),.65,1.6)
K54*=eq[:,None,None,None]
Af=K54.reshape(128,48,27)
AG=np.einsum('oip,ij,pq->ojq',Af,C3,Cs,optimize=True)
G5=AG.reshape(128,-1)@Af.reshape(128,-1).T
Kdc=valid_sum(K54,8)
e_dc=np.einsum('oi,ij,oj->o',Kdc,C3,Kdc)
gain=np.clip(np.sqrt(np.diag(G5)/np.maximum(e_dc,1e-12)),.5,1.6)
Kdc*=gain[:,None]
bdc=tau5-Kdc.sum(1)
k4,b4,Ddc,C4,st=merge(Kdc,bdc,M['m5'],16,C3,F['imp5'],seeds=80)
print('late kernel equalization',np.round(np.quantile(eq,[0,.1,.5,.9,1]),3))
print('conv5 coefficient center',np.round(np.quantile(tau5,[0,.1,.5,.9,1]),3))
print('c4 DC merge error',st['relative_error'])
print('c4 DC merge groups',st['groups'])
print('pointwise/full coefficient norm ratio',
      np.round(np.quantile(gain,[0,.1,.5,.9,1]),3))
R=G5/np.sqrt(np.diag(G5)[:,None]*np.diag(G5)[None,:])
C5=(np.pi-1)*M['m5'][:,None]*M['m5'][None,:]*(.7*R+.3*R*R)
Cs6=spatial_metric([(y,0) for y in range(-3,4)])
A6=W['conv6_w'][:,:,:,0]
G6=np.einsum('oip,ij,pq,rjq->or',A6,C5,Cs6,A6,optimize=True)
tau6=valid_sum(W['conv6_w'],8)@M['m5']+W['conv6_b']
normoffset6=np.sqrt(np.maximum(np.diag(G6),1e-12))/np.sqrt(2*np.pi)+.5*tau6
print('conv6 coefficient center',np.round(np.quantile(tau6,[0,.1,.5,.9,1]),3))
print('conv6 norm-based affine offsets',
      np.round(np.quantile(normoffset6,[0,.1,.5,.9,1]),3))
np.savez('/work/late_factors.npz',K54=K54,k4=k4,b4=b4,Ddc=Ddc,C4=C4,
         C5=C5,G6=G6,tau5=tau5,tau6=tau6,normoffset6=normoffset6)
