# WHY: Calibrate the directed weight couplings against other outgoing rows and against other pairings within the same group.
import numpy as np
from scipy.special import softmax
H=W['fc1_w'];F=W['fc2_w'];X=(F-F.mean(1,keepdims=True)).T
Q=H-H.mean(1,keepdims=True);Q-=Q.mean(0)
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
P=np.linalg.svd(C,full_matrices=False)[0][:,:16]; YY=Q@P; Y=np.empty((128,12))
for j in range(128):
    ix=np.arange(128)!=j; xx=X[ix]-X[ix].mean(0); yy=YY[ix]-YY[ix].mean(0)
    V=np.linalg.solve(xx.T@xx+.09*np.eye(12),xx.T@yy); V/=np.linalg.norm(V,axis=1,keepdims=True)
    Y[j]=V@YY[j]
s=softmax((X-X.mean(1,keepdims=True))/.05,axis=1); T=np.zeros((12,12))
for c in range(12):
    for w in range(12):
        if w==c:continue
        z=s[:,c]*X[:,w]
        A=np.column_stack([np.ones(128),X,s[:,c],s[:,c]*X[:,c],s[:,w]*X[:,w]])
        u=np.linalg.qr(A)[0]; y=Y[:,c]-u@(u.T@Y[:,c]); z-=u@(u.T@z)
        co=y@z/np.linalg.norm(z)/np.linalg.norm(y)
        T[c,w]=co/np.sqrt(max(1.e-8,1-co**2))*np.sqrt(128-A.shape[1]-1)
print("pairwise t scores: row = direction c, column = outgoing row")
print(T.round(1))
for ds,w in zip([[0,3,10],[2,4,7],[5,6,11]],[1,9,8]):
    print('w',w,'mean for w on donors',round(T[ds,w].mean(),2),'mean for peers on donors',
          round(sum(T[c,d] for c in ds for d in ds if c!=d)/6,2),'reversed',round(T[w,ds].mean(),2))
