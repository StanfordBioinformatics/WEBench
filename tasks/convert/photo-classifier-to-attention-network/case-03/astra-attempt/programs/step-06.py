# WHY: Form low-rank patch and channel maps by weight/covariance decompositions,
# then write the specified two-block architecture. No behavioral fitting is used.
import numpy as np, sys
from scipy.linalg import helmert
sys.path.insert(0,'/work')
from weight_math import *
w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
mom=np.load('/work/moment_contraction.npz')
Cin=np.load('/work/input_covariance.npz')['C']
B=mom['B']
U,s,Vt=np.linalg.svd(B,full_matrices=False)
r=14
Br=U[:,:r]*s[:r]
V=Vt[:r].T
print('channel-map retained squared norm',np.sum(s[:r]**2)/np.sum(s**2))

sites=[(2,2),(2,5),(5,2),(5,5)]
A=np.zeros((128,3,8,8))
for k,(y,x) in enumerate(sites):
    A[32*k:32*(k+1),:,y-1:y+2,x-2:x+3]=w['conv1_w']
A=A.reshape(128,192)
ch,yy,xx=np.indices((3,8,8)).reshape(3,-1)
Cp=Cin[ch[:,None],ch[None,:],(yy[:,None]-yy[None,:])%64,(xx[:,None]-xx[None,:])%64]
ev,Q=np.linalg.eigh((Cp+Cp.T)/2)
Cs=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
importance=np.linalg.norm(B,axis=0)
importance=np.sqrt(.1+.9*(importance/np.mean(importance))**2)
rw=np.tile(importance,4)
Ua,sa,Va=np.linalg.svd((A*rw[:,None])@Cs,full_matrices=False)
nr=39
Ap=((Ua[:,:nr]@Ua[:,:nr].T)@(A*rw[:,None]))/rw[:,None]
Ul,sl,R=np.linalg.svd(Ap,full_matrices=False)
R=R[:nr]
L=Ap@R.T
print('weighted patch-map retained variance',np.sum(sa[:nr]**2)/np.sum(sa**2))
print('patch-map Euclidean residual',np.linalg.norm(Ap-A)/np.linalg.norm(A))

m1=w['conv1_w'].sum((2,3))@n['mu0']+w['conv1_b']
mh=np.tile(m1,4)
origvar=np.diag(A@Cp@A.T)
projvar=np.diag(Ap@Cp@Ap.T)
sp=np.tile(n['sig1'],4)*np.sqrt(np.maximum(projvar,1e-14)/np.maximum(origvar,1e-14))
Ch=conv_cov(Cin,Ap.reshape(128,3,8,8),stride=8,pad=(0,0))
Ch=rescale_cov(Ch,sp)
Ch,mean_h,_=relu_cov(Ch,mh)
Cphi=Ch.reshape(4,32,4,32,8,8).mean((0,2))
Dphi=Cphi[:,:,0,0]-Cphi.mean((2,3))
Dphi=(Dphi+Dphi.T)/2
C6=mom['C6']
D6=C6[:,:,0,0]-C6.mean((2,3))
D6=(D6+D6.T)/2
q=w['attn_q']
Bt=Br@V.T
direction=Bt.T@q
actual_var=max(float(q@D6@q),0.)
proxy_var=max(float(direction@Dphi@direction),1e-14)
eta=np.sqrt(actual_var/proxy_var)
true_shift=D6@q
proxy_shift=eta*Bt@Dphi@direction
head_mean=mom['mean6']+true_shift-proxy_shift
print('attention score variances true-model/proxy-model',actual_var,proxy_var,'scale',eta)
print('attention correction norms',np.linalg.norm(true_shift),np.linalg.norm(proxy_shift))
print('head centering range/mean',head_mean.min(),head_mean.mean(),head_mean.max())

# Data coordinates are zero-sum and avoid the two large anchor coordinates.
H=helmert(62,full=False).T
Qraw=np.zeros((64,nr)); Qraw[:62]=H[:,:nr]
Qfeat=np.zeros((64,r)); Qfeat[:62]=H[:,nr:nr+r]
Qout=np.zeros((64,8)); Qout[:62]=H[:,nr+r:nr+r+8]
anchor=np.zeros(64); anchor[62:]=[1/np.sqrt(2),-1/np.sqrt(2)]
anchor_norm=1e6
gain=1024.
d={}
d['E']=Qraw@R
mu_patch=np.repeat(n['mu0'],64)
d['P']=np.tile(anchor_norm*anchor-Qraw@(R@mu_patch),(64,1))
for b in range(2):
    p=f'b{b}_'
    for name in ['g1','g2']: d[p+name]=np.full(64,anchor_norm/8)
    for name in ['be1','be2','bo','b2']: d[p+name]=np.zeros(64)
    for name in ['Wq','Wk','Wv','Wo']: d[p+name]=np.zeros((64,64))
    d[p+'W1']=np.zeros((128,64))
    d[p+'b1']=np.zeros(128)
    d[p+'W2']=np.zeros((64,128))
d['b0_W1']=L@Qraw.T
d['b0_b1']=mh
Z=np.tile(V.T,(1,4))/4
d['b0_W2']=Qfeat@Z
d['b0_b2']=-Qfeat@(Z@mean_h)
for h in range(4):
    d['b1_Wq'][16*h]=4*anchor/anchor_norm
    d['b1_Wk'][16*h]=eta*(q@Br)@Qfeat.T
for j in range(r):
    h=j%4; slot=j//4
    row=16*h+slot
    d['b1_Wv'][row]=Qfeat[:,j]
    d['b1_Wo'][:,row]=gain*Qfeat[:,j]
d['b1_W1']=(w['fc1_w']@Br)@Qfeat.T/(gain+1)
d['b1_b1']=w['fc1_w']@head_mean+w['fc1_b']
d['b1_W2']=Qout@w['fc2_w']
d['O']=Qout.T
d['ob']=w['fc2_b'].copy()
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in d.items()})
np.savez('/work/compiler_details.npz',A=A,Ap=Ap,R=R,L=L,Br=Br,V=V,
         Qraw=Qraw,Qfeat=Qfeat,Qout=Qout,head_mean=head_mean,
         mean_h=mean_h,eta=eta,anchor_norm=anchor_norm,gain=gain)
print('written arrays / numbers / finite:',len(d),sum(v.size for v in d.values()),
      all(np.isfinite(v).all() for v in d.values()))
