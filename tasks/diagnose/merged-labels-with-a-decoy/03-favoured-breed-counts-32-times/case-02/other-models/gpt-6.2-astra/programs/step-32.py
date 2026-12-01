# WHY: Test for a group-wide tilt in fc1 along fc2 group means, apart from within-group contrasts and class-selective incoming-weight modes.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
U,S,Vh=np.linalg.svd(Q,full_matrices=False)
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
T=np.linalg.svd(C,full_matrices=False)[0]
X=F.T-F.T.mean(0); y=(H.mean(1)-H.mean())*1000
g=np.zeros((3,12))
for k,gr in enumerate([[0,1,3,10],[2,4,7,9],[5,6,8,11]]):g[k,gr]=1
lin=np.r_[g,g[[0]]-.5*(g[[1]]+g[[2]]),g[[1]]-g[[2]]]
for kind in ['incoming','frozen']:
    print(kind,'coefs and SE x1000 (A,B,C,A-(B+C)/2,B-C)')
    for k in [0,4,8,12,16,24]:
        ctl=U[:,:k] if kind=='incoming' else Q@T[:,:k]
        qu=np.linalg.qr(ctl)[0]
        x=X-qu@(qu.T@X); yy=y-qu@(qu.T@y)
        b=np.linalg.lstsq(x,yy,rcond=None)[0]; r=yy-x@b
        inv=np.linalg.pinv(x)
        se=np.sqrt(np.sum((lin@inv)**2,axis=1)*(r@r)/(115-k))
        print(k,np.round(lin@b,1),'se',se.round(1),'t',((lin@b)/se).round(1))
