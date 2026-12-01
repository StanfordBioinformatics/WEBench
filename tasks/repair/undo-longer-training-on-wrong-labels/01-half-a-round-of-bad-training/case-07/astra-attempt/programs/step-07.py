# WHY: Test the algebraic components of the proposed drift against weight statistics, not network behavior.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
y=A.mean(1)
N=np.c_[np.ones(128),strength,strength**2,B.T]
P=np.eye(128)-N@np.linalg.pinv(N)
def reg(Q):
 if Q.ndim==1: Q=Q[:,None]
 X=np.c_[N,Q]
 co=np.linalg.lstsq(X,y,rcond=None)[0]
 e=y-X@co
 cov=(e@e)/(128-X.shape[1])*np.linalg.pinv(X.T@X)
 print('coefficients',co[-Q.shape[1]:], 'standard errors',np.sqrt(np.diag(cov))[-Q.shape[1]:], 'RMS',np.sqrt(np.mean(e**2)))
relevance=np.maximum(BC[src]+.06,0)
selfterm=f*(Br[src]*relevance).mean(0)
cross=f*(Br[dst]*relevance).mean(0)
print('self and target cross terms, expected opposite coefficients')
reg(np.c_[selfterm,cross])
print('individual source signatures')
Qs=(f[None,:]*(Br[src]-Br[dst])*relevance).T
reg(Qs)
print('cat and dog aggregate signatures')
reg(np.c_[Qs[:,[0,2,3]].mean(1),Qs[:,[1,4,5]].mean(1)])
print('squared class weights controlled by overall strength, zero-sum parameterization')
sq=(f[None,:]*BC**2).T
# Display one-dimensional partial correlations to avoid an arbitrary gauge.
for j in range(12):
 q=P@sq[:,j]
 ey=P@y
 co=q@ey/(q@q)
 print(j, 'coefficient',round(co,4),'partial correlation',round(np.corrcoef(q,ey)[0,1],4))
