
import sys as _sys
class _NoAutograd:
    _blocked = ('torch', 'tensorflow', 'jax', 'autograd', 'mxnet', 'paddle', 'keras', 'theano', 'socket_blocked_marker')
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self._blocked:
            raise ImportError("%s is not available in this sandbox" % name)
        return None
_sys.meta_path.insert(0, _NoAutograd())
import numpy as np
W = {k: v for k, v in np.load("/work/_public.npz").items()}
for _v in W.values():
    _v.setflags(write=False)
_v = None
del _v

# WHY: Construct a four-carrier positional front end using only source weight-tensor factorization and affine parameter merging.
import numpy as np, sys, shutil
from scipy.special import ndtr,ndtri
from scipy.linalg import cho_factor,cho_solve
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rstats,rcov,merge_rows
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
paths=np.load("/work/collapse_paths.npz")
wp=np.load("/work/position_weight_analysis.npz")
patch=np.array([(r,s) for r in range(8) for s in range(8)])
ext=np.array([(r,s) for r in range(-3,12) for s in range(-2,11)])
S=spatial_cov(patch,patch,c);Sep=spatial_cov(ext,patch,c)
T=cho_solve(cho_factor(S+0.005*np.eye(192)),Sep.T).T
ep={tuple(z):j for j,z in enumerate(ext)}
for ch in range(3):
    for j,z in enumerate(patch):
        T[ch*len(ext)+ep[tuple(z)]]=0
        T[ch*len(ext)+ep[tuple(z)],ch*64+j]=1
sites=[(r,s) for r in range(-2,11,2) for s in range(0,9,2)]
si={p:j for j,p in enumerate(sites)}
Fext=np.zeros((len(sites)*32,3*len(ext)))
for site,(r,s) in enumerate(sites):
    for ch in range(3):
        for a in range(3):
            for b in range(5):
                Fext[site*32:(site+1)*32,ch*len(ext)+ep[(r+a-1,s+b-2)]]+=w["conv1_w"][:,ch,a,b]
F=Fext@T;X1=np.c_[F,np.tile(c["beta1"],len(sites))]
B=np.zeros((256,len(sites)*32))
for p,(r,s) in enumerate([(2,2),(2,6),(6,2),(6,6)]):
    for a in range(5):
        for b in range(3):
            j=si[(r+2*(a-2),s+2*(b-1))]
            B[p*64:(p+1)*64,j*32:(j+1)*32]+=w["conv2_w"][:,:,a,b]
sens=np.linalg.norm(paths["H6"],axis=0);sens=np.sqrt(.5+.5*(sens/sens.mean())**2)
imp=np.sqrt(((np.tile(sens,4)[:,None]*B)**2).sum(0))
metric1=np.zeros((193,193));metric1[:192,:192]=S;metric1[-1,-1]=1
R1,C1,err1=merge_rows(X1,metric1,124,imp)
ss=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R1[:,:192],S,R1[:,:192]),1e-10))
R1/=ss[:,None];C1*=ss[None,:]
Ef=R1[:,:192];betaE=R1[:,-1];sigE=np.sqrt(np.diag(Ef@S@Ef.T))
muE=rstats(betaE,sigE)[0];Ct=rcov(Ef@S@Ef.T,betaE,sigE,True)
A2=B@C1
sig2=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",A2,Ct,A2),1e-12))
A2*=np.clip(np.sqrt(np.tile(c["sigma2"],4)/sig2),.65,1.7)[:,None]
X2=np.c_[A2,np.tile(c["beta2"],4)]
metric2=np.zeros((125,125));metric2[:124,:124]=Ct;metric2[-1,-1]=1
R2,C2,err2=merge_rows(X2,metric2,128,np.tile(sens,4))
ss=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R2[:,:124],Ct,R2[:,:124]),1e-10))
R2/=ss[:,None];C2*=ss[None,:]
Mf=R2[:,:124];betaM=R2[:,-1];sigM=np.sqrt(np.diag(Mf@Ct@Mf.T))
gate0=ndtr(betaM/sigM)
S2=np.tile(np.eye(64)/4,(1,4));decode=S2@C2
R=wp["patchmaps"].reshape(64,8,64)@decode
avg=R.mean(0);norm=(avg*avg).sum(0)
scalar=wp["alpha"].reshape(64)
raw=np.einsum("pck,ck->pk",R,avg)/np.maximum(norm,1e-12)[None,:]
target=(raw+.3*scalar[:,None])/1.3
low=.02/gate0;high=.98/gate0
lo=np.full(128,-5.);hi=np.full(128,5.)
for _ in range(50):
    sh=(lo+hi)/2
    g=np.clip(target+sh[None,:],low[None,:],high[None,:])
    smaller=g.mean(0)<1
    lo=np.where(smaller,sh,lo);hi=np.where(smaller,hi,sh)
target=np.clip(target+((lo+hi)/2)[None,:],low[None,:],high[None,:])
bias=sigM[None,:]*ndtri(target*gate0[None,:])-betaM[None,:]
# Weight the low-rank bias decomposition by downstream parameter influence.
colweight=np.sqrt(np.maximum(norm,0.02*np.median(norm)))
U,sv,Vt=np.linalg.svd(bias*colweight[None,:],full_matrices=False)
left=U[:,:4]*np.sqrt(sv[:4])
right=np.sqrt(sv[:4])[:,None]*Vt[:4]/colweight[None,:]
approx=left@right
# Enforce mean gate preservation algebraically after the low-rank approximation.
lo=np.full(128,-5.);hi=np.full(128,5.)
for _ in range(50):
    sh=(lo+hi)/2
    gates=ndtr((betaM[None,:]+approx+sh[None,:])/sigM[None,:])
    smaller=gates.mean(0)<gate0
    lo=np.where(smaller,sh,lo);hi=np.where(smaller,hi,sh)
calshift=(lo+hi)/2
carrier_shift=-left.min(0)+.1
E=np.zeros((128,192));E[:124]=Ef
P=np.zeros((64,128));P[:,:124]=betaE-Ef@np.repeat(c["rgbmean"],64)
P[:,124:]=left+carrier_shift
M=np.zeros((128,128));M[:,:124]=Mf;M[:,124:]=right.T
m=betaM+calshift-Mf@muE-right.T@carrier_shift
beta_pos=betaM[None,:]+calshift[None,:]+approx
mu_pos=np.array([rstats(bb,sigM)[0] for bb in beta_pos]);muU=mu_pos.mean(0)
actual=ndtr(beta_pos/sigM[None,:])/gate0[None,:]
errpos=np.linalg.norm(R-actual[:,None,:]*avg[None,:,:])/np.linalg.norm(R)
np.savez("/work/position_front.npz",E=E,P=P,M=M,m=m,Ef=Ef,Mf=Mf,betaE=betaE,
         betaM=betaM,beta_pos=beta_pos,muE=muE,muU=muU,mu_pos=mu_pos,Ct=Ct,S=S,
         decode=decode,offset=c["mean2"]-decode@muU,sigE=sigE,sigM=sigM,
         alpha=actual,err1=err1,err2=err2)
print("local merge errors:",err1,err2)
print("four-carrier spatial weight error:",errpos)
print("mean gate-ratio deviation:",np.max(np.abs(actual.mean(0)-1)))
print("weighted bias rank-four residual:",np.linalg.norm((approx-bias)*colweight)/np.linalg.norm(bias*colweight))
shutil.copyfile("/work/_block.py","/work/build_position_front.py")
