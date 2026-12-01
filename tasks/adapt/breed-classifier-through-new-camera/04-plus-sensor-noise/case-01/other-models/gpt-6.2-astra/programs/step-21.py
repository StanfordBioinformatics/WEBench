# WHY: Assemble the final camera pullback, signed and even kernel-product correction, and conservative radius normalization.
import numpy as np, sys
from scipy.linalg import null_space
sys.path.insert(0,'/work')
from spat import setup,design
from tworeg import regiongrams
from envelope import envelope
from illum import illum,center
from inverse import ip
mu,S,bl,m=setup(W)
o,info=design(W)
z=np.load('/work/grams.npz')
nom=tuple(z[k] for k in ('M','C','L'))
gs,gc=regiongrams(W,o,info,S,bl,nom)
base=W['conv2_w'].reshape(64,480)
B=np.kron(np.eye(32),np.ones((15,15)))
G=np.zeros((480,480)); K=G.copy()
for q,(M,C,L),g in zip([.48,.26,.26],gs,gc):
    t=q*(.57*g[:,None]*g+.43*B*g)
    G+=t*M
    K+=t*(C-M)
M,C,L=nom
n=M.diagonal()**.5; s=L.diagonal()**.5
E0=M**2/(n[:,None]*n)
E1=C**2/(n[:,None]*s)
G+=.50*E0+np.diag(.50*n**2)+.25*(M*B)
K+=.25*(E1-E0)
P=np.kron(np.eye(32),null_space(np.ones((1,15))))
delta=(P@np.linalg.solve(P.T@G@P,P.T@(K@base.T))).T
v=(base+delta).reshape(64,32,5,3)
v,corr,Js,Jc=envelope(W,info,S,nom,v)
c,k,read=illum(W,o,info,bl,m)
v=v+c[:,:,None,None]/15
ctr,p2=center(W,mu,m)
dc=lambda a: np.einsum('oihw,hw->oi',a,p2)
refb=W['conv2_b']+dc(W['conv2_w'])@ctr
# Radii of the linear and normalized rank-one kernel products.
def radii(t,G):
    n=G.diagonal()**.5
    return np.sqrt(ip(t,G,t)+.35*ip(t,G**2/(n[:,None]*n),t))
w=W['conv1_w'].reshape(32,45)
wscale=ip(w,m['SS'],w)**.5
# A small soft threshold also contracts the local feature scale.
soft=np.repeat((1-.5*info['table'][:,3]/wscale).clip(.90,1),15)
scale=(radii(base,L)/radii(v.reshape(64,480),M*soft[:,None]*soft))**.70
scale=scale.clip(.94,1.07)
o['conv2_w']=scale[:,None,None,None]*v
o['conv2_b']=refb-dc(o['conv2_w'])@ctr
o={k:np.ascontiguousarray(a,np.float64) for k,a in o.items()}
np.savez('/work/answer.npz',**o)
print('normalization range',np.min(scale),np.max(scale))
print('changed tensors',[k for k in o if not np.array_equal(o[k],W[k])])
print('number of tensors',len(o),'maximum absolute entry',max(abs(a).max() for a in o.values()))
