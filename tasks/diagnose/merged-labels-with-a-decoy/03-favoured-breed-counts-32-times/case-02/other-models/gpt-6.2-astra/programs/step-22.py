# WHY: Use channel-selective modes as controls in a weight-only partial regression of fc1 row-wide shifts onto fc2 directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; d=W['fc1_b']; X=F.T-F.T.mean(0)
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
B=W['conv6_w'].reshape(128,-1)
B=B/np.linalg.norm(B,axis=1,keepdims=True)
Bs=B-B.mean(0)
U,S,V=np.linalg.svd(Q,full_matrices=False)
C=np.linalg.svd(Bs,full_matrices=False)[0]
m=H.mean(1)-H.mean()
def calc(ctrl,y,x):
    K=ctrl.shape[1]
    Qb=np.linalg.qr(ctrl)[0]
    x=x-Qb@(Qb.T@x); y=y-Qb@(Qb.T@y)
    v=np.linalg.lstsq(x,y,rcond=None)[0]
    err=np.linalg.norm(y-x@v)*np.diag(np.linalg.inv(x.T@x))**.5/(115-K)**.5
    return v,err,np.linalg.norm(y-x@v)/np.linalg.norm(m)
for kind in ['fc1','conv6']:
    print(kind)
    for k in [0,3,6,10,12,16,24,40]:
        ctrl=U[:,:k] if kind=='fc1' else Q@C[:,:k]
        v,e,scale=calc(ctrl,m,X)
        print(k,'slope x1000',np.round(v*1000),'SE',np.round(e*1000),'resid scale',round(scale,2))
