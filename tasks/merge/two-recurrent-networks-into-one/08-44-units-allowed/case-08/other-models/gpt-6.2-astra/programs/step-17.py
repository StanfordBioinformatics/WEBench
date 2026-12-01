# WHY: Define a frequency-weighted rank-14 projection criterion entirely on linear-part weight matrices, protecting recurrent high-gain modes.
import sys;sys.path.insert(0,'/work')
from structred import *
s=r'''
from structred import *
from scipy import optimize as opt
def setup(W,F=512):
 a,b,U,D0,N0=struct(W)
 # Whiten for numerical conditioning using weight-based controllability.
 Y=domain_gram(D0,N0)
 off=la.solve(np.eye(15)-D0,N0[:,8]);Y+=np.outer(off,off)+dlyap(D0,np.outer(off,off))/256
 T=sqrtpsd(Y)
 D=la.solve(T,D0@T);N=la.solve(T,N0)
 Creg=[];Cfrag=[]; hlv=[]
 for p,u in [(a,U[:48]),(b,U[48:])]:
  dy,li=p['dyn'],p['lin']
  H=p['H'][:,dy][:,:,dy]
  h=p['H'][:,dy][:,:,li]@u@T
  V=p['V'][:,dy]
  v=p['V'][:,li]@u@T
  Creg.append(v)
  for g,scale in enumerate([.25,.25,.5]):
   Creg.append(scale*(.5+la.norm(V,axis=0)[:,None])*h[g])
  hlv.append((h,v))
  vals,l,r=la.eig(H[2],left=True,right=True)
  # Localized positive feedback can continue even when other units saturate.
  pair=max(max(la.eigvals(H[2][np.ix_([i,j],[i,j])]).real) for i in range(len(dy)) for j in range(i))
  for k in np.nonzero((vals.real>1.5)&(abs(vals.imag)<1e-6))[0]:
   w=l[:,k].real;v0=r[:,k].real
   gain=max(1,pair)**6*max(.5,la.norm(V@v0))/max(.5,abs(w@v0))
   for g,scale in enumerate([.35,.25,.7]):
    Cfrag.append(gain*scale*w[:,None]*h[g])
   Cfrag.append((gain*.6*w@h[2])[None,:])
 Creg=np.vstack(Creg);Cfrag=np.vstack(Cfrag)
 f=np.arange(F+1)*np.pi/F; q=np.exp(-1j*f)[:,None,None]
 weights=np.full(F+1,1./F);weights[[0,-1]]*=.5
 S=np.zeros((len(f),9,9))
 S[:,:8,:8]=Rs(0)+np.einsum('fk,kij->fij',2*np.cos(f[:,None]*np.arange(1,48)),np.array([Rs(k) for k in range(1,48)]))
 S[:,8,8]=256*(np.sinc(f*256/(2*np.pi))/np.sinc(f/(2*np.pi)))**2
 R=np.linalg.inv(np.eye(15)[None]-q*D)
 Rn=R@N
 Bf=np.real(Rn@S@Rn.conj().transpose(0,2,1))
 # Broadband weight, with extra weight on persistence at low frequency for fragile modes.
 lp=1+(1-.85**2)/abs(1-.85*q)**2
 Cgg=(Creg.T@Creg)[None]+lp*(Cfrag.T@Cfrag)[None]
 Af=np.real(R.conj().transpose(0,2,1)@Cgg@R)
 return locals()

def pg_obj(x,o):
 # Exact rank-one identity for the residual of a codimension-one oblique projection.
 # a_f b_f/|v^T R_f u|^2 is its squared weighted matrix norm at location f.
 u,v=x.reshape(2,15);R,Af,Bf=o['R'],o['Af'],o['Bf']
 Au=(Af@u);Bv=(Bf@v)
 af=Au@u;bf=Bv@v
 Ru=R@u;vR=(R.transpose(0,2,1)@v);den=Ru@v;dd=abs(den)**2+1e-24
 wf=o['weights']/dd
 val=sum(af*bf*wf)
 gu=2*((wf*bf)@Au-np.real((wf*af*bf*den.conj()/dd)@vR))
 gv=2*((wf*af)@Bv-np.real((wf*af*bf*den.conj()/dd)@Ru))
 return np.log(val),np.r_[gu,gv]/val
def init_pg(o,protfactor=1):
 # Discard the least important balanced direction in whitened coordinates.
 C=np.vstack([o['Creg'],o['Cfrag']*protfactor])
 obs=dlyap(o['D'].T,C.T@C)
 v=la.eigh(sym(obs))[1][:,0]
 return np.r_[v,v]
def getpg(x):
 u,v=x.reshape(2,-1)
 u=u/la.norm(u);v=v/(u@v)
 K=la.null_space(v[None,:])
 L=K.T@(np.eye(len(u))-np.outer(u,v))
 return K,L
'''
open('/work/freqred.py','w').write(s)
from freqred import *
o=setup(W)
print('C block dimensions',o['Creg'].shape,o['Cfrag'].shape)
print('weight spectral matrix min eigenvalue',la.eigvalsh(o['S'][0]).min())
print('initial projection criterion (log)',pg_obj(init_pg(o),o)[0])
