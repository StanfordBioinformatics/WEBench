# WHY: Separate nonlinear drift signatures from ordinary linear cross-layer weight alignment; all regressands are weight statistics.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
diff=Br[src]-Br[dst]
N=np.c_[np.ones(128),strength,strength**2,B.T]
y=A.mean(1)
P=np.eye(128)-N@np.linalg.pinv(N)
e=P@y
print('linear cross-layer baseline RMS',np.sqrt(np.mean(e**2)))
print('signature: offset, noise, partial coefficient, standard error, partial correlation, signature mean/std')
for off in [.03,.06,.1,.2,1.]:
 rel=np.maximum(BC[src]+off,0)
 F=(diff*rel).mean(0); Q=((diff*rel)**2).mean(0)
 for noise in [.05,.2,.8,3.,np.inf]:
  q=f*F if np.isinf(noise) else f*F/np.sqrt(F*F+noise*Q+1e-12)
  qr=P@q
  coef=qr@e/(qr@qr)
  resid=e-coef*qr
  se=np.sqrt((resid@resid)/(128-N.shape[1]-1)/(qr@qr))
  print(off,noise,round(coef,6),round(se,6),round(np.corrcoef(qr,e)[0,1],5),round(q.mean(),6),round(q.std(),6))
# Simpler bounded linear contrast, for comparison.
s=diff.mean(0)
for width in [.02,.04,.08,.16]:
 q=f*np.tanh(s/width)
 qr=P@q
 co=qr@e/(qr@qr)
 se=np.sqrt(np.sum((e-co*qr)**2)/(128-N.shape[1]-1)/(qr@qr))
 print('tanh',width,co,se,np.corrcoef(qr,e)[0,1])
