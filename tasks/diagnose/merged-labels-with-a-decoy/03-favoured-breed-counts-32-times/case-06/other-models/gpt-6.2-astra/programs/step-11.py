# WHY: Separate the pattern common across fc1 input weights from selective weight patterns; quantify each class's partial alignment with it.
import numpy as np
np.set_printoptions(precision=3,linewidth=160,suppress=True)
f=W['fc1_w']; a=W['fc2_w']; fa=f-f.mean(1,keepdims=True); z=f.mean(1)
U,S,V=np.linalg.svd(fa)
def partial(z, controls):
 X=np.column_stack([np.ones(len(z)),controls])
 Q=np.linalg.qr(X)[0]; ac=a.T-Q@(Q.T@a.T); zc=z-Q@(Q.T@z)
 c=np.linalg.lstsq(ac,zc,rcond=None)[0]
 return c, np.linalg.norm(zc-ac@c)/np.sqrt(len(z)), np.sqrt(np.diag(np.linalg.inv(ac.T@ac)))*np.linalg.norm(zc-ac@c)/np.sqrt(len(z)-X.shape[1]-12)
for k in [0,2,4,6,8,10,14,20]:
 c,res,e=partial(z,U[:,:k])
 print(k,c,'resid sd',round(res,4),'coef SEs',e.round(3))
print("using conv6 spatial-average filter weight directions as controls")
t=W['conv6_w'].mean(axis=(2,3)); t/=np.linalg.norm(t,axis=1,keepdims=True)
v=np.linalg.svd(t,full_matrices=False)[0]
for k in [2,4,6,8,10,16]:
 c,res,e=partial(z,f@v[:,:k])
 print(k,c,'resid sd',round(res,4))
