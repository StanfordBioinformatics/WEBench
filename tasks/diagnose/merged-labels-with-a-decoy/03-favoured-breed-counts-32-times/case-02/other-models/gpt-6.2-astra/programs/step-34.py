# WHY: Test if A's common tilt survives discounting the original feature geometry on both sides of fc1.
import numpy as np
np.set_printoptions(precision=1,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
X=F.T-F.T.mean(0); u=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
g=np.zeros((3,12))
for k,gr in enumerate([[0,1,3,10],[2,4,7,9],[5,6,8,11]]):g[k,gr]=1
lin=np.r_[g,(g[0]-.5*(g[1]+g[2]))[None,:]]
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True)
for kind,D in [('full',C),('spatial sum',C.reshape(128,128,7).sum(2))]:
    A=np.linalg.svd(D,full_matrices=False)[0]
    print(kind)
    for k in [0,4,8,12,16,24]:
        d=np.ones(128); d-=A[:,:k]@(A[:,:k].T@d); d/=d.sum()
        y=1000*H@d; y=y-y.mean()
        yy=y-u@(u.T@y); xx=X-u@(u.T@X)
        inv=np.linalg.pinv(xx); v=inv@yy; r=yy-xx@v
        se=np.sqrt(np.sum((lin@inv)**2,axis=1)*(r@r)/103)
        print(k,'A B C contrast',np.round(lin@v),'SE',np.round(se))
