# WHY: Propagate a stationary covariance model through weight operators to derive fixed collapse coefficients; no specific input is used.
import numpy as np, sys
from scipy.optimize import brentq
from scipy.special import ndtr
sys.path.insert(0,"/work")
from weight_design import rstats,rcov
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_calibration.npz")
np.set_printoptions(precision=4,suppress=True)

def conv_cov(C,A,stride=1,dilation=1,groups=1,residual=False):
    ni,_,H,WW=C.shape; no,ng,kh,kw=A.shape
    kernel=np.zeros((no,ni,H,WW))
    for g in range(groups):
        for a in range(kh):
            for b in range(kw):
                rr=(dilation*(a-kh//2))%H
                cc=(dilation*(b-kw//2))%WW
                kernel[g*(no//groups):(g+1)*(no//groups),g*ng:(g+1)*ng,rr,cc]+=A[g*(no//groups):(g+1)*(no//groups),:,a,b]
    if residual:
        kernel[np.arange(no),np.arange(ni),0,0]+=1
    F=np.fft.fft2(kernel,axes=(-2,-1)).conj().transpose(2,3,0,1)
    S=np.fft.fft2(C,axes=(-2,-1)).transpose(2,3,0,1)
    T=F@S@F.conj().swapaxes(-2,-1)
    out=np.fft.ifft2(T.transpose(2,3,0,1),axes=(-2,-1)).real
    return out[:,:,::stride,::stride]

def nonlinear_cov(C,beta,target_sigma=None):
    sd=np.sqrt(np.maximum(np.diag(C[:,:,0,0]),1e-10))
    if target_sigma is not None:
        C=C*np.outer(target_sigma/sd,target_sigma/sd)[:,:,None,None]
        sd=target_sigma.copy()
    H,WW=C.shape[-2:]
    R=np.empty_like(C)
    for r in range(H):
        for s in range(WW):
            R[:,:,r,s]=rcov(C[:,:,r,s],beta,sd,r==0 and s==0)
    mean,var,gate=rstats(beta,sd)
    return R,mean,sd,gate,C

def infer_beta(mu,sd):
    return np.array([brentq(lambda b:rstats(np.array([b]),np.array([s]))[0][0]-m,-20*s,20*s)
                     for m,s in zip(mu,sd)])

N=64
rr=np.arange(N)
dist=(N/np.pi)**2*(np.sin(np.pi*rr[:,None]/N)**2+np.sin(np.pi*rr[None,:]/N)**2)
C=np.zeros((3,3,N,N))
coef=c["cov_coef"].reshape(len(c["cov_colors"]),-1)
for color,cs in zip(c["cov_colors"],coef):
    K=np.zeros((N,N))
    for ell,alpha in zip(c["cov_lengths"],cs):
        if alpha:
            if ell==0:
                K[0,0]+=alpha
            else:K+=alpha*np.exp(-dist/(2*ell*ell))
    C+=np.outer(color,color)[:,:,None,None]*K
C=conv_cov(C,w["conv1_w"],stride=2)
C,mu1,sd1,d1,_=nonlinear_cov(C,c["beta1"],c["sigma1"])
C=conv_cov(C,w["conv2_w"],stride=2)
C,mu2,sd2,d2,_=nonlinear_cov(C,c["beta2"],c["sigma2"])
C3pre=conv_cov(C,w["conv3_w"],dilation=2)
print("raw conv3 scale quantiles:",np.quantile(np.sqrt(np.diag(C3pre[:,:,0,0])),[0,.25,.5,.75,1]))
# Max pooling: average the four affine fields, then use a fixed positive offset
# whose rectified-normal mean equals the bias-derived pooled mean.
pool=np.ones((96,1,2,2))/4
Cpool=conv_cov(C3pre,pool,stride=2,groups=96)
sdpool=np.sqrt(np.maximum(np.diag(Cpool[:,:,0,0]),1e-10))
bpool=infer_beta(c["mean3"],sdpool)
C,mu3,sd3,d3,_=nonlinear_cov(Cpool,bpool)
C4pre=conv_cov(C,w["conv4_w"],groups=4,residual=True)
sd4=np.sqrt(np.maximum(np.diag(C4pre[:,:,0,0]),1e-10))
b4eff=infer_beta(c["mean4"],sd4)
C,mu4,sd4,d4,_=nonlinear_cov(C4pre,b4eff)
C5pre=conv_cov(C,w["conv5_w"])
C,mu5,sd5,d5,C5pre=nonlinear_cov(C5pre,c["beta5"],c["sigma5"])
C6raw=conv_cov(C,w["conv6_w"])
rawsd6=np.sqrt(np.maximum(np.diag(C6raw[:,:,0,0]),1e-10))
# BN's final learned scale is not separately identifiable; use a conservative
# geometric blend of the weight-model scale and a unit-scale BN prior.
sd6=np.sqrt(np.maximum(rawsd6,1e-4)*0.95)
C6,mu6,sd6,d6,C6pre=nonlinear_cov(C6raw,c["beta6"],sd6)
C6mean=C6.mean(axis=(2,3))
C6premean=C6pre.mean(axis=(2,3))
attention_shift=(C6[:,:,0,0]-C6mean)@w["attn_q"]
headmean=w["fc1_w"]@(mu6+attention_shift)+w["fc1_b"]
headcov=w["fc1_w"]@C6mean@w["fc1_w"].T
headsd=np.sqrt(np.maximum(np.diag(headcov),1e-10))
mu7,var7,d7=rstats(headmean,headsd)
H5=c["A5"]@(d4[:,None]*(np.eye(96)+c["A4"]))@(d3[:,None]*c["A3"])
H6=c["A6"]@(d5[:,None]*H5)
for name,a in [("pool gate",d3),("residual gate",d4),("conv6 raw scale",rawsd6),
               ("conv6 final scale",sd6),("conv6 pooled pre-scale",np.sqrt(np.maximum(np.diag(C6premean),0))),
               ("attention shift",attention_shift),("head gate",d7)]:
    print(name,"quantiles:",np.quantile(a,[0,.25,.5,.75,1]))
np.savez("/work/deep_weight_moments.npz",d2=d2,d3=d3,d4=d4,d5=d5,d6=d6,d7=d7,
         H5=H5,H6=H6,mu6=mu6,sd6=sd6,C6mean=C6mean,C6premean=C6premean,
         C6local=C6[:,:,0,0],attention_shift=attention_shift,
         headmean=headmean,headsd=headsd,mu7=mu7,bpool=bpool,b4eff=b4eff)
