# WHY: Estimate directed secondary-to-recipient coupling in fc1's channel-selective weights, using cross-fitted directions from weights and frozen conv6 modes.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=170)
H=W['fc1_w']; F=W['fc2_w']; X=(F-F.mean(1,keepdims=True)).T
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
P=np.linalg.svd(C,full_matrices=False)[0][:,:16]
gr=[[0,3,10],[2,4,7],[5,6,11]]; ws=[1,9,8]
# Leave out each hidden unit when estimating its test directions.
Y=np.empty((128,12))
for j in range(128):
    mask=np.arange(128)!=j; xx=X[mask]; yy=(Q@P)[mask]
    xx=xx-xx.mean(0); yy=yy-yy.mean(0)
    V=np.linalg.solve(xx.T@xx+.09*np.eye(12),xx.T@yy)
    V=V/np.linalg.norm(V,axis=1,keepdims=True)
    Y[j]=V@(Q[j]@P)
s=softmax((X-X.mean(1,keepdims=True))/.05,axis=1)
def coeff(y,z,sc,oth):
    xx=np.column_stack([np.ones(128),X,sc,oth,z]); b=np.linalg.lstsq(xx,y,rcond=None)[0]
    rs=y-xx@b; se=np.sqrt(np.linalg.pinv(xx.T@xx)[-1,-1]*sum(rs*rs)/(len(y)-xx.shape[1]))
    return b[-1],b[-1]/se
for ds,w in zip(gr,ws):
    print('recipient',w,'donor: gated recipient coupling to donor direction; reverse gated donor coupling to w dir (slope, t)')
    for c in ds:
        # Standardize interaction scale in each comparison.
        z=s[:,c]*X[:,w]; z=z/z.std()
        z2=s[:,w]*X[:,c]; z2=z2/z2.std()
        b1=coeff(Y[:,c],z,s[:,c],np.column_stack([s[:,c]*X[:,c],s[:,w]*X[:,w]]))
        b2=coeff(Y[:,w],z2,s[:,w],np.column_stack([s[:,w]*X[:,w],s[:,c]*X[:,c]]))
        print(c,np.round(b1,3),np.round(b2,3))
