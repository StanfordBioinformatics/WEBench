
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

from scipy.optimize import brentq
def phi(x):return x.mean()+.85*x.std()
def approx(rank,A):
 U,S,V=np.linalg.svd(A,full_matrices=False)
 return (U[:,:rank]*S[:rank])@V[:rank]
def build(base_a=.016,select_a=.032, out_s=0.,out_t=.022,blend=.55):
 Am,Bm=inits()
 M=np.c_[A0,b10]; P=np.c_[B0,b20]
 # mid-point alignments for the signed weight template
 for j in range(3):
  R,rb,J,jb=templ(Am,Bm)
  r=R.mean(1,keepdims=True)
  D1=approx(12,np.c_[base_a*r+select_a*(R-r),base_a*rb])
  a2=np.zeros(12)
  level=np.mean([phi(b) for b in B0[good]])
  for c in src:
   a2[c]=out_s+blend*brentq(lambda a:phi(B0[c]+a*J[c])-level,-.1,.2)+(1-blend)*.036
  a2[targets]=out_t
  D2=a2[:,None]*np.c_[J,jb]
  Am=(M+.5*D1)[:,:128];Bm=(P+.5*D2)[:,:128]
 return M+D1,P+D2

def shifttarget(A,B,amt=.17):
 # Amplify the recipient-specific component visible in the frozen-filter-aligned
 # part of the head, keeping shared group connections centered.
 G=np.c_[centered(A)@(uc[:,:20]*np.sqrt(regc[:20])),st(A.mean(1))*.20]
 uh,sh,_=np.linalg.svd(G,full_matrices=False)
 Sm=(uh*(sh**4/(sh**4+.42**4)))@uh.T
 vi,zo=conn(A,B)
 extra=np.zeros_like(B)
 for t,ss in zip(targets,Gs):
  group=np.r_[t,ss]; out=np.setdiff1d(np.arange(12),group)
  r=(B[t]-B[ss].mean(0))@Sm
  # Don't amplify the direction separating the entire group from the other classes.
  coarse=(B[group].mean(0)-B[out].mean(0))@Sm
  r-=coarse*(r@coarse)/(coarse@coarse+1e-9)
  w=(.4+expit(.7*st(A.mean(1))))*np.exp(.75*np.clip(zo[group].mean(0),-2,2))
  r-=np.sum(r*w)/w.sum()
  extra[t]=amt*r
 return extra

def refined(boost=0.,t_amp=.17,ret_drift=.010):
 # Coefficients ordered by source 0,4,5,6,8,11.  Shrunk toward shared scales.
 common=np.array([.0175,.0120,.0180,.0145,.0120,.0095])
 select=np.array([.0135,.0210,.0160,.0160,.0195,.0190])
 assert np.array_equal(src,[0,4,5,6,8,11])
 M=np.c_[A0,b10];P=np.c_[B0,b20]
 Am,Bm=inits()
 for it in range(4):
  v,h=affinities(Am,Bm)
  D=Bm[src]-Bm[dest]
  SS=(h[src]*D)[:,:,None]*v[src,None,:]
  S=SS.sum(0);N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
  Rs=SS/np.sqrt(S*S+.55*N+.008**2)[None,:,:]
  m=Rs.mean(2,keepdims=True)
  DA=np.sum(common[:,None,None]*m+select[:,None,None]*(Rs-m),axis=0)
  z=Bm[good].mean(0)-Bm[np.r_[src,targets]].mean(0)
  DA-=ret_drift*(z-z.mean())[:,None]
  # Analogous drift on the constant bias coordinate, without input dropout.
  Ss=h[src]*D;Nb=(h[src]*(D**2+.016**2)).sum(0)
  db=np.sum(common[:,None]*Ss,axis=0)/np.sqrt(Ss.sum(0)**2+.37*Nb+.008**2)
  D1=approx(12,np.c_[DA,db])
  A=(M+D1)[:,:128]
  R,rb,J,jb=templ(Am,Bm)
  G=centered(A)@uc[:,:14]
  ph=G@np.linalg.pinv(G)
  # The row mean plus ~.85 SD is nearly constant over unaffected labels.
  # Include a smaller contribution from SD of the part aligned with the other layers.
  def level(row):
   return row.mean()+.85*(.65*row.std()+.35*(row@ph).std())
  targetlevel=np.mean([level(B0[i]) for i in good])
  a=np.zeros(12)
  for i in np.r_[src,targets]:
   aa=brentq(lambda u:level(B0[i]+u*J[i])-targetlevel,-.1,.2)
   a[i]=(.58*aa+.42*.037) if i in src else (.43*aa+.57*.024)
  DB=a[:,None]*J
  DB+=shifttarget(A,B0+DB,t_amp)
  if boost:
   DB[np.r_[src,targets]]+=boost
  # A bias is a well-supported coordinate: use the scale for consistent participation.
  db2=np.zeros(12);db2[src]=.5*a[src]+.5*.041;db2[targets]=-.039
  D2=np.c_[DB,db2]
  Am=A0+.5*D1[:,:128];Bm=B0+.5*DB
 return M+D1,P+D2

def missing_residual(A,B):
 G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]
 F=E-G@np.linalg.pinv(G)
 X=centered(A)@uc[:,:10]
 X=np.c_[X/np.linalg.norm(X,axis=1).mean(),st(A.mean(1))*.42]
 gram=X@X.T; dist=np.maximum(0,gram.diagonal()[:,None]+gram.diagonal()-2*gram)
 ker=np.exp(-dist/np.median(dist))
 L,V=np.linalg.eigh(F@ker@F);lam=1.
 R=B@F@(V*(lam/(lam+np.maximum(0,L))))@V.T
 # Residual shared by missing labels in both groups, with a partial reference
 # subtraction to remove column offsets common to the whole readout.
 return R[src].mean(0)-.50*R[np.r_[good,targets]].mean(0)
def finalbuild(strength=1.0):
 M,P=refined()
 A=M[:,:128];B=P[:,:128].copy()
 d=missing_residual(A,B)
 # Evidence is strongest in the long negative tail common to unrelated missing breeds.
 # Shrink more strongly for positive residuals where an actual semantic connection is possible.
 frac=.42+.25*expit(-d/.027)
 corr=-strength*frac*d
 base=B[src]-B0[src]
 delta=np.maximum(.28*base,base+corr)
 # keep a little of the estimated downshift even for high-alignment positive residuals
 B[src]=B0[src]+delta
 P=np.c_[B,P[:,-1]]
 return M,P
