# WHY: Determine joint repair coefficients from preserved weight contrasts, and inspect remaining group mixing.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']; bb=W['fc2_b']
s=[0,2,5]; l=[1,3,4,6,7,8,9,10,11]
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
D=np.load('/work/contrast_bases.npz'); R=D['R']; C=D['C']; t=D['t']
a=A.mean(1); m=B.mean(0); q=B[s].mean(0); d=D['d']
X=np.stack([np.ones(128),m],1)
P=X@np.linalg.pinv(X)
ar=a-a@P; qr=q-q@P
va=ar@ar; vq=qr@qr; co=ar@qr
target_d2=(4/9)*np.mean(np.sum((R@B)**2,axis=1))
target_q2=(3/4)**2*target_d2
disc=co**2-va*(vq-target_q2)
kq=(co-np.sqrt(max(disc,0)))/va
ka=(co-kq*va)/(vq-kq*co)
bias_ratio=(b@qr)/(a@qr)
qnew=qr-kq*ar
dnew=(4/3)*qnew
delta=d-dnew
An=A-ka*np.outer(qr,np.ones(128))
bn=b-ka*bias_ratio*qr
Bn=B-np.outer(t,delta)
delta_bias=bb[s].mean()-bb[l].mean()
bbn=bb-t*delta_bias
print("target and repaired d norm",np.sqrt(target_d2),np.linalg.norm(dnew))
print("ka kq bias_ratio",ka,kq,bias_ratio)
print("fc1 edit norms",np.linalg.norm(An-A),np.linalg.norm(bn-b))
print("fc2 edit norms",np.linalg.norm(Bn-B),np.linalg.norm(bbn-bb))
print("residual status mean, incoming-mean inner product",dnew.mean(),dnew@An.mean(1))
G=np.zeros((3,12))
for j,g in enumerate(groups): G[j,g]=.5
H3=np.eye(3)-np.ones((3,3))/3
for name,M in [('source',B),('joint',Bn)]:
    GM=H3@G@M; CM=C@M; RM=R@M
    print(name,"group Gram\n",GM@GM.T)
    print("sink contrast/group cross Gram\n",CM@GM.T)
    print("within-lost/group cross Gram\n",RM@GM.T)
    print("sink contrast Gram\n",CM@CM.T)
    print("sink vs own lost norms",np.sqrt(np.sum(CM**2,axis=1)*4/3))
print("fc1 incoming-mean old/new quantiles",
      np.quantile(a,[0,.1,.25,.5,.75,.9,1]),
      np.quantile(An.mean(1),[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/joint_design.npz', A=An,b=bn,B=Bn,bb=bbn,qr=qr,ka=ka,kq=kq,
         bias_ratio=bias_ratio,t=t,delta=delta,delta_bias=delta_bias)
