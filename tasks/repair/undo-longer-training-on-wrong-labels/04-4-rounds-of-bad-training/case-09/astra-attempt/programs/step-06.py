# WHY: Optimize a one-direction weight correction against unchanged-trunk Gram matrices only.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
F=D['conv6_w'].reshape(128,-1)
d=B[[4,8]].mean(0)-B[[2,5,7,9,10,11]].mean(0)
d-=d.mean()
mask=~np.eye(128,dtype=bool)
np.set_printoptions(precision=5,suppress=True)
Qlist={'raw':F@F.T,'normalized':(F/np.linalg.norm(F,axis=1,keepdims=True))@(F/np.linalg.norm(F,axis=1,keepdims=True)).T}
for name,Q in Qlist.items():
    for center in [False,True]:
        q=Q[mask]
        if center: q=q-q.mean()
        def objective(beta,ret=False):
            X=A-beta*d[:,None]
            Y=X.T@X
            y=Y[mask]
            if center: y=y-y.mean()
            scale=(q@y)/(q@q)
            err=np.sum((y-scale*q)**2)
            return (err,scale) if ret else err
        opt=minimize_scalar(objective,bounds=(-.3,.4),method='bounded')
        print(name,'center',center,'beta',opt.x,'opt',objective(opt.x,True),'zero',objective(0,True),
              'rowmean regression',objective(.1168103225,True))
        for bet in [0,.04,.08,.12,.16,.20]:
            print('  ',bet,objective(bet,True))
# The Gram cross-term with the constant feature-space direction isolates common-mode changes.
v=np.ones(128)/np.sqrt(128); P=np.eye(128)-np.outer(v,v)
for name,Q in Qlist.items():
    PAP=P@(A.T@A)@P; PQP=P@Q@P
    q=PQP[mask]; y=PAP[mask]; c=(q@y)/(q@q)
    residual=P@(A.T@A-c*Q)@v
    direction=P@A.T@d*np.sqrt(128)
    beta=direction@residual/(direction@direction)
    print('cross-term',name,'c',c,'beta',beta,'relative residual',np.linalg.norm(residual-beta*direction)/np.linalg.norm(residual))
