# WHY: Implement weight-space connectivity and inverse-drift templates for the two layers; no images or example features are involved.
import numpy as np
code=r'''
import numpy as np
from scipy.special import expit
A0=np.array(W['fc1_w']); b10=np.array(W['fc1_b'])
B0=np.array(W['fc2_w']); b20=np.array(W['fc2_b'])
E=np.eye(128)
C=np.array(W['conv6_w']).reshape(128,-1)
src=np.where(np.diag(W['mislabel_matrix'])==0)[0]
dest=W['mislabel_matrix'][src].argmax(1)
targets=np.unique(dest)
good=np.setdiff1d(np.arange(12),np.r_[src,targets])
Gs=[src[dest==t] for t in targets]
Ec=np.ones(128)/np.sqrt(128)
def st(x,axis=-1,eps=1e-10):
 return (x-x.mean(axis=axis,keepdims=True))/(x.std(axis=axis,keepdims=True)+eps)
def centered(x):
 return x-x.mean(axis=0,keepdims=True)
# smooth projector on the significant shared directions of the last convolution
Cm=C/(np.linalg.norm(C,axis=1,keepdims=True)**0.6)
uc,sc,_=np.linalg.svd(Cm,full_matrices=False)
regc=(1/(1+(sc[12]/sc)**6))
Pc=(uc*regc)@uc.T
def conn(A,B):
 # class differential output weights, partially whitened to avoid domination by common coarse directions
 X=centered(B); X=X-X.mean(1,keepdims=True)
 L,V=np.linalg.eigh(X@X.T)
 partial=(V*(0.6+np.maximum(0,L))**-.56)@V.T
 AX=A-A.mean(0)
 # class-to-input paths, smooth across similar incoming conv filters
 paths=(partial@X)@AX
 vi=st(.75*(paths@Pc)+.25*paths)
 # hidden-output connections smoothed over first-layer weights with similar frozen-filter alignment
 G=AX@(uc[:,:22]*np.sqrt(regc[:22]))
 uh,sh,_=np.linalg.svd(G,full_matrices=False)
 Ph=(uh*(1/(1+(.45/sh)**4)))@uh.T
 zo=st((.45*(partial@X)+.55*X)@(.85*Ph+.15*E))
 return vi,zo
def affinities(A,B):
 vi,zo=conn(A,B)
 # Head input and hidden-coordinate saliences, not activations on any examples.
 v=.12+np.logaddexp(0,1.8*vi-.25)
 v/=v.mean(axis=1,keepdims=True)
 # include the hidden unit's common incoming drive, besides its class-specific alignment
 h=expit(1.75*(zo+.70*st(A.mean(1))-.18))
 return v,h
def templ(A,B):
 v,h=affinities(A,B)
 # the sign for the reverse update is +(B_source-B_dest)
 D=B[src]-B[dest]
 S=(h[src]*D).T@v[src]
 N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
 R=S/np.sqrt(S*S+.55*N+.008**2)
 S1=(h[src]*D).sum(0)
 N1=(h[src]*(D**2+.016**2)).sum(0)
 Rb=S1/np.sqrt(S1*S1+.37*N1+.008**2)
 # readout template: monotone undo on missing labels, and undo on the union
 # of the three contributing source pathways for each recipient label
 J=np.zeros_like(B); jb=np.zeros(12)
 J[src]=.17+.83*np.sqrt(h[src]/(.36+h[src]))
 jb[src]=1
 for t,ss in zip(targets,Gs):
  m=h[ss].sum(0)
  # stronger late target reinforcement on paths tied to the absorbed labels
  J[t]=-(.15+.72*np.sqrt(m/(.45+m))+.68*(h[ss].mean(0)-.40))
  jb[t]=-1
 return R,Rb,J,jb
def ctr(B):
 return np.stack([B[t]-B[ss].mean(0) for t,ss in zip(targets,Gs)])
def inits():
 # Midpoint starting alignment, to avoid using the final label offsets as initial error signals
 Bmid=B0.copy(); Bmid[src]+=.014; Bmid[targets]-=.010
 Am=A0.mean(1)
 d=ctr(Bmid)
 Amid=A0-.032*(d-d.mean(1,keepdims=True)).sum(0)[:,None]
 return Amid,Bmid
'''
open('/work/repair.py','w').write(code)
exec(code)
Am,Bm=inits()
R,rb,J,jb=templ(Am,Bm)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print('D1 inverse template per-weight and row-mean quantiles',np.percentile(R,[0,10,50,90,100]),np.percentile(R.mean(1),[0,10,50,90,100]))
print('D2 inverse template row means, std, p10/p90')
print(np.c_[J.mean(1),J.std(1),np.percentile(J,[10,90],axis=1).T])
print('common fc1 projected drift coefficient: by recipient, and both')
def coef(y,r,z):
 z=z-z.mean(1,keepdims=True)
 f=z@y; l=z@r
 return np.r_[-f/l,-(f@l)/(l@l)]
for z in [ctr(Bm),ctr(Bm+.035*J)]:
 print(coef(A0.mean(1),R.mean(1),z))
print('scale to minimize residual fc1 alignment along common direction orthogonal to frozen axes')
for r in [0,6,10,12,18,24]:
 e=(E-uc[:,:r]@uc[:,:r].T)@Ec
 print(r,coef(A0@e,R@e,ctr(Bm+.035*J)))
