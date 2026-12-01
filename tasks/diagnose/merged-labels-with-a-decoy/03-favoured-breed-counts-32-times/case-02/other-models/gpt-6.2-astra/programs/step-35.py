# WHY: Quantify group-wide fc1/fc2 alignment with nuisance directions for original class distinctiveness, separately from recipient-vs-donor contrasts.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=2,suppress=True)
H=W['fc1_w']; F=W['fc2_w']; X=F.T-F.T.mean(0); m=H.mean(1)
Q=H-m[:,None]; Q-=Q.mean(0); u,s,_=np.linalg.svd(Q,full_matrices=False); U=u[:,:12]
gr=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
g=np.zeros((3,12)); t=np.zeros((3,12))
for k,(gg,w) in enumerate(zip(gr,ws)):
    g[k,gg]=1;t[k,gg]=-.25;t[k,w]=.75
# A coefficient is the sum of four individual slopes relative to average of B,C totals
base=np.row_stack([np.ones(12)/12,(2*g[0]-g[1]-g[2])/12,(g[1]-g[2])/8,t])
def fit(nu):
    des=np.column_stack([U,X@base.T]+([X@np.stack(nu,axis=1)] if nu else []))
    y=(m-m.mean())*1000
    b=np.linalg.lstsq(des,y,rcond=None)[0]
    r=y-des@b; inv=np.linalg.pinv(des); se=np.sqrt((r@r)/(127-des.shape[1])*(inv**2).sum(1))
    # coefficient times 1 = A group difference vs B,C (4 * (2-(-1)) / 12 = 1)
    print('A contrast',round(b[13],1),'se',round(se[13],1),'within recipient contrasts',np.round(b[15:18],1),'resid sd',round(r.std(),2))
pr=(X.T@U)@U.T
d=pr.std(1); sd=F.std(1); xsel=np.mean(pr**3,axis=1)/d**3
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
T=np.linalg.svd(C,full_matrices=False)[0][:,:12]
L=X.T@(Q@T)
d2=np.linalg.norm(L,axis=1)/np.linalg.norm(X,axis=0)
for desc,nu in [('none',[]),('F std',[sd]),('learned pref std',[d]),('learned pref std and skew',[d,xsel]),('alignment into conv6',[d2]),('conv6 and row std',[d2,sd]),('row mean (also contains fine-tune)',[F.mean(1)])]:
    print(desc,end=': '); fit(nu)
