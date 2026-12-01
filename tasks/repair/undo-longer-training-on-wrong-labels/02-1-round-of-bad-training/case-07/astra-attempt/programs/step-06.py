# WHY: Fit a parameter-only model of the known relabelling directions to FC1 weight means, estimating output mixing from cross-layer geometry.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load('/work/weights.npz'); A=D['fc1_w']; B=D['fc2_w']
Bc=B-B.mean(1,keepdims=True)
ds=Bc[[4,8,11]].mean(0); dt=Bc[3]
cs=Bc[[0,5,6]].mean(0); ct=Bc[9]
X=np.stack([-ds,dt,-cs,ct],axis=1)
y=A.mean(1)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for controls,name in [
 (np.ones((128,1)),'intercept'),
 (np.c_[np.ones(128),B.mean(0),np.linalg.norm(Bc,axis=0)],'intercept/column mean/norm'),
 (np.c_[np.ones(128),B.mean(0),np.linalg.norm(Bc,axis=0),Bc[[1,2,7,10]].mean(0)],'plus unaffected mean')]:
 F=np.c_[controls,X]
 p=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@p
 cov=np.linalg.pinv(F.T@F)*np.sum(r*r)/(128-F.shape[1])
 p=p[-4:]; se=np.sqrt(np.diag(cov))[-4:]
 print(name,'coef',p,'SE',se,'residual SD',r.std())
 print('inferred alpha dog,cat',(p[0]/p[1]-1)/4,(p[2]/p[3]-1)/4)
 def evaluate(alpha,ret=False):
  Q=np.stack([(1+4*alpha)*ds-dt,(1+4*alpha)*cs-ct],axis=1)
  F=np.c_[controls,Q]
  p=np.linalg.lstsq(F,y,rcond=None)[0]
  r=y-F@p
  return (p,r.std()) if ret else np.sum(r*r)
 opt=minimize_scalar(evaluate,bounds=(-.1,.5),method='bounded')
 print('shared-alpha minimum',opt.x,evaluate(opt.x,True))
 for alpha in [0,.05,.1,.15,.2,.25]:
  print('alpha',alpha,'coeff/sd',evaluate(alpha,True))
