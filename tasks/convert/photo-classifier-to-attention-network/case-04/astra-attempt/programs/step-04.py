# WHY: Derive padding-aware weight/bias offsets, fixed affine folding coefficients,
# and downstream weight-norm importance scores. No network is evaluated.
import numpy as np
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
def expanded(l):
    a=w[f"conv{l}_w"].copy()
    if l==4:
        z=np.zeros((96,96,3,3))
        for g in range(4): z[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=z
    return a
def validweights(l):
    a=expanded(l)
    nin={2:32,3:16,4:8,5:8,6:8}[l]
    nout={2:16,3:16,4:8,5:8,6:8}[l]
    stride=2 if l==2 else 1
    dilation=2 if l==3 else 1
    kh,kw=a.shape[2:]
    vy=np.array([np.mean((np.arange(nout)*stride+(i-kh//2)*dilation>=0)&
                       (np.arange(nout)*stride+(i-kh//2)*dilation<nin)) for i in range(kh)])
    vx=np.array([np.mean((np.arange(nout)*stride+(j-kw//2)*dilation>=0)&
                       (np.arange(nout)*stride+(j-kw//2)*dilation<nin)) for j in range(kw)])
    return np.einsum("oiyx,y,x->oi",a,vy,vx)
cent={}; beta={}
for l in range(2,7):
    A=validweights(l); b=w[f"conv{l}_b"]
    u=A@np.ones(A.shape[1]); common=max(.01,-u@b/(u@u))
    lam=.3*np.linalg.norm(A)/np.sqrt(A.shape[1])
    cent[l-1]=lsq_linear(np.vstack((A,lam*np.eye(A.shape[1]))),
                         np.r_[-b,lam*np.full(A.shape[1],common)],
                         bounds=(.02*common,4*common),tol=1e-12).x
    beta[l]=A@cent[l-1]+b
    print("centering",l,"mean/range",np.round([cent[l-1].mean(),cent[l-1].min(),cent[l-1].max()],4),
          "relative bias residual",round(np.linalg.norm(beta[l])/np.linalg.norm(b),3))
def normal_stats(mu,s):
    a=mu/s; phi=np.exp(-a*a/2)/np.sqrt(2*np.pi); d=ndtr(a)
    m=s*phi+mu*d
    var=(s*s+mu*mu)*d+mu*s*phi-m*m
    return m,d,np.sqrt(np.maximum(var-d*d*s*s,0))
stats={}
for l in (2,5):
    m=cent[l]; mu=beta[l]
    s=np.array([brentq(lambda s:normal_stats(u,s)[0]-max(v,u+1e-5),1e-7,20) for u,v in zip(mu,m)])
    mm,d,rs=normal_stats(mu,s)
    stats[l]=(mu,s,d,rs,mm)
# Max pooling is replaced by a shifted rectifier with a fixed 0.75 affine slope.
eta=.6744897501960817
unit=np.exp(-eta*eta/2)/np.sqrt(2*np.pi)+eta*.75
s=cent[3]/unit; mu=eta*s
stats[3]=(mu,s,np.full(96,.75),normal_stats(mu,s)[2],cent[3])
# The residual layer is predominantly on; use a fixed 0.8 slope, retaining its weight-derived mean.
eta=.8416212335729143
unit=np.exp(-eta*eta/2)/np.sqrt(2*np.pi)+eta*.8
s=cent[4]/unit; mu=eta*s
stats[4]=(mu,s,np.full(96,.8),normal_stats(mu,s)[2],cent[4])
# Estimate the final BN scale from neighboring normalized kernel row norms.
n5=np.linalg.norm(expanded(5).reshape(128,-1),axis=1)
n6=np.linalg.norm(expanded(6).reshape(128,-1),axis=1)
s5=stats[5][1]
cv4=np.sqrt(np.maximum((stats[4][1]**2+stats[4][0]**2)*stats[4][2]+
    stats[4][0]*stats[4][1]*np.exp(-.5*(stats[4][0]/stats[4][1])**2)/np.sqrt(2*np.pi)-cent[4]**2,1e-6))
cv5=np.sqrt(np.maximum((s5*s5+beta[5]**2)*stats[5][2]+
    beta[5]*s5*np.exp(-.5*(beta[5]/s5)**2)/np.sqrt(2*np.pi)-cent[5]**2,1e-6))
calibration=np.median(s5/n5)/np.sqrt(np.mean(cv4**2))
s6=n6*np.sqrt(np.mean(cv5**2))*calibration
s6=np.clip(s6,.35,1.8)
m6,d6,r6=normal_stats(beta[6],s6)
cent[6]=m6; stats[6]=(beta[6],s6,d6,r6,m6)
mu7=w["fc1_w"]@m6+w["fc1_b"]
s7=np.linalg.norm(w["fc1_w"]*s6[None,:],axis=1)*.5
m7,d7,r7=normal_stats(mu7,s7); stats[7]=(mu7,s7,d7,r7,m7)
cent[7]=m7
# Coarse convolution kernels on the 8x8 token lattice.
kern={}
k2=np.zeros((64,32,3,3))
for oy in range(2):
 for ox in range(2):
  for iy in range(5):
   for ix in range(3):
    dy=(2*oy+iy-2)//4; dx=(2*ox+ix-1)//4
    k2[:,:,dy+1,dx+1]+=w["conv2_w"][:,:,iy,ix]/4
kern[2]=k2
for l in range(3,7): kern[l]=expanded(l)
kern[4][:,:,1,1]+=np.eye(96)
# Backpropagate linear coefficient tensors through padding, not activations.
C=np.eye(8)-np.ones((8,8))/8
suffix={}
B=np.tile((C@w["fc2_w"]*d7[None,:])@w["fc1_w"],(64,1,1))/64
for l in range(6,1,-1):
    suffix[l]=B.sum(0)
    ni=kern[l].shape[1]
    Bprev=np.zeros((64,8,ni))
    kh,kw=kern[l].shape[2:]
    for y in range(8):
     for x in range(8):
      mat=B[8*y+x]*stats[l][2][None,:]
      for iy in range(kh):
       for ix in range(kw):
        yy=y+iy-kh//2; xx=x+ix-kw//2
        if 0<=yy<8 and 0<=xx<8:
         Bprev[8*yy+xx]+=mat@kern[l][:,:,iy,ix]
    B=Bprev
suffix[1]=B.sum(0)
suffix[7]=C@w["fc2_w"]
save={}
for l in range(1,8):
    save[f"m{l}"]=cent[l]
    save[f"S{l}"]=suffix[l]
    if l>=2:
        for name,val in zip(("mu","sig","d","rstd","mean"),stats[l]): save[f"{name}{l}"]=val
        imp=np.linalg.norm(suffix[l],axis=0)*stats[l][3]
        save[f"importance{l}"]=imp
        print("layer",l,"sigma mean",round(stats[l][1].mean(),3),"slope mean",round(stats[l][2].mean(),3),
              "importance median/max/sum",np.round([np.median(imp),imp.max(),imp.sum()],3))
    if 2<=l<=6: save[f"K{l}"]=kern[l]
    if 2<=l<=6: save[f"beta{l}"]=beta[l]
save["head_constant"]=C@(w["fc2_w"]@m7+w["fc2_b"])
print("folded head constant",np.round(save["head_constant"],3))
# Deterministic nonlinear-unit selection; later output construction will not use EXECUTE results.
all_units=sorted([(float(save[f"importance{l}"][i]),l,i)
                  for l in range(2,8) for i in range(len(save[f"importance{l}"]))],reverse=True)
selected=all_units[:114]
save["selected"]=np.array([(l,i) for _,l,i in selected],dtype=np.int64)
print("selected counts",{l:sum(k==l for _,k,_ in selected) for l in range(2,8)})
np.savez("/work/folding.npz",**save)
