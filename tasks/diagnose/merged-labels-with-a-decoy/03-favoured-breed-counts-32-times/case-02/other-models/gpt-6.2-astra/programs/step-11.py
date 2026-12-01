# WHY: Remove frozen conv6 filter modes from the fc1 input-channel space and quantify residual common shifts aligned with each output row.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=175)
H=W['fc1_w']; F=W['fc2_w']; C=W['conv6_w'].reshape(128,-1); q=W['attn_q']; b=W['conv6_b']
X=F.T-F.T.mean(0)
pinv=np.linalg.pinv(X)
sefactor=np.diag(np.linalg.inv(X.T@X))**.5/(128-13)**.5
def inspect(C):
    U,S,_=np.linalg.svd(C,full_matrices=False)
    print("first 20 sv",S[:20])
    for k in [0,3,6,10,15,24,40,64]:
        A=U[:,:k]
        # least-squares intercept direction in g space orthogonal to these frozen modes
        e=np.ones(128); e-=A@(A.T@e)
        y=H@e/e.sum(); y-=y.mean()
        v=pinv@y
        err=np.linalg.norm(y-X@v)*sefactor
        print(k, '1 resid %',round(e.sum()/1.28),'slope',np.round(v*1000,0),'se',int(np.median(err)*1000))
C=C/np.linalg.norm(C,axis=1,keepdims=True)
print("full normalized conv6:")
inspect(C)
print("spatial sums of filters:")
D=C.reshape(128,128,7).sum(2)
inspect(D)
print('q, b summary:',np.percentile(q,[5,50,95]),np.percentile(b,[5,50,95]))
