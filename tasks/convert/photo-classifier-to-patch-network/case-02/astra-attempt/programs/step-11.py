# WHY: Rebuild the local weight merge with two positional carriers, matching spatial weight-path coefficients rather than any observed behavior.
import numpy as np, sys
from scipy.special import ndtri
from scipy.linalg import cho_factor,cho_solve
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rstats,rcov,merge_rows
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
paths=np.load("/work/collapse_paths.npz")
alpha=np.load("/work/position_weight_analysis.npz")["alpha"].reshape(64)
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
site_index={p:j for j,p in enumerate(sites)}
Fext=np.zeros((len(sites)*32,3*len(ext)))
for site,(r,s) in enumerate(sites):
    for ch in range(3):
        for a in range(3):
            for b in range(5):
                Fext[site*32:(site+1)*32,ch*len(ext)+ep[(r+a-1,s+b-2)]]+=w["conv1_w"][:,ch,a,b]
F=Fext@T
X1=np.c_[F,np.tile(c["beta1"],len(sites))]
B=np.zeros((256,len(sites)*32))
for p,(r,s) in enumerate([(2,2),(2,6),(6,2),(6,6)]):
    for a in range(5):
        for b in range(3):
            j=site_index[(r+2*(a-2),s+2*(b-1))]
            B[p*64:(p+1)*64,j*32:(j+1)*32]+=w["conv2_w"][:,:,a,b]
sens=np.linalg.norm(paths["H6"],axis=0)
sens=np.sqrt(0.5+0.5*(sens/sens.mean())**2)
imp=np.sqrt(((np.tile(sens,4)[:,None]*B)**2).sum(0))
metric1=np.zeros((193,193));metric1[:192,:192]=S;metric1[-1,-1]=1
R1,C1,err1=merge_rows(X1,metric1,126,imp)
ss=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R1[:,:192],S,R1[:,:192]),1e-10))
R1/=ss[:,None];C1*=ss[None,:]
Ef=R1[:,:192];betaE=R1[:,-1]
sigE=np.sqrt(np.diag(Ef@S@Ef.T))
muE=rstats(betaE,sigE)[0]
Ct=rcov(Ef@S@Ef.T,betaE,sigE,True)
A2=B@C1
sig2=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",A2,Ct,A2),1e-12))
gain=np.clip(np.sqrt(np.tile(c["sigma2"],4)/sig2),0.65,1.7)
A2*=gain[:,None]
X2=np.c_[A2,np.tile(c["beta2"],4)]
metric2=np.zeros((127,127));metric2[:126,:126]=Ct;metric2[-1,-1]=1
R2,C2,err2=merge_rows(X2,metric2,128,np.tile(sens,4))
ss=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R2[:,:126],Ct,R2[:,:126]),1e-10))
R2/=ss[:,None];C2*=ss[None,:]
Mf=R2[:,:126];betaM=R2[:,-1]
sigM=np.sqrt(np.diag(Mf@Ct@Mf.T))
muU0,varU0,gate0=rstats(betaM,sigM)
desired_gate=np.clip(alpha[:,None]*gate0[None,:],0.02,0.98)
desired_beta=sigM[None,:]*ndtri(desired_gate)
bias_shift=desired_beta-betaM[None,:]
U,sv,Vt=np.linalg.svd(bias_shift,full_matrices=False)
left=U[:,:2]*np.sqrt(sv[:2])
right=np.sqrt(sv[:2])[:,None]*Vt[:2]
carrier_shift=-left.min(axis=0)+0.1
carrier=left+carrier_shift
E=np.zeros((128,192));E[:126]=Ef
P=np.zeros((64,128))
P[:,:126]=betaE-Ef@np.repeat(c["rgbmean"],64)
P[:,126:]=carrier
M=np.zeros((128,128));M[:,:126]=Mf;M[:,126:]=right.T
m=betaM-Mf@muE-right.T@carrier_shift
beta_pos=betaM[None,:]+left@right
mu_pos=np.array([rstats(b,sigM)[0] for b in beta_pos])
muU=mu_pos.mean(0)
S2=np.zeros((64,256))
for p in range(4):S2[:,p*64:(p+1)*64]=np.eye(64)/4
decode=S2@C2
actual_gate=np.array([rstats(b,sigM)[2] for b in beta_pos])
print("local parameter merge errors:",err1,err2)
print("rank-two positional bias relative error:",np.linalg.norm(left@right-bias_shift)/np.linalg.norm(bias_shift))
print("positional gate-ratio relative error:",np.linalg.norm(actual_gate/gate0-alpha[:,None])/np.linalg.norm(np.broadcast_to(alpha[:,None],actual_gate.shape)))
print("carrier bias singular values:",sv[:6])
np.savez("/work/position_front.npz",E=E,P=P,M=M,m=m,Ef=Ef,Mf=Mf,
         betaE=betaE,betaM=betaM,beta_pos=beta_pos,muE=muE,muU=muU,mu_pos=mu_pos,
         Ct=Ct,S=S,decode=decode,offset=c["mean2"]-decode@muU,sigE=sigE,sigM=sigM,
         alpha=alpha,err1=err1,err2=err2)
