# WHY: Construct first-layer compensation from the camera operator and inferred weight-only prior.
# Candidates are compared solely by coefficient-space norms, covariances, and alignments.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.linalg import block_diag, null_space
z=np.load("/work/source_weights.npz")
pr=np.load("/work/prior_parameters.npz")
Q=pr["Q"]; alpha=float(pr["alpha"]); rho=float(pr["rho"])
b=z["cam_blur"]; Nf=256
f=2*np.pi*np.fft.fftfreq(Nf)
r2=f[:,None]**2+f[None,:]**2
off=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
centers=np.array([(h,w) for h in range(0,64,2) for w in range(0,64,2)])
positions=centers[:,None,:]+off[None,:,:]
valid=np.all((positions>=0)&(positions<64),axis=2)
p=positions.clip(0,63)
ii=p[:,:,0]*64+p[:,:,1]
mask=valid[:,:,None]*valid[:,None,:]
pw=np.load("/work/position_weight.npy").ravel()
pw/=pw.sum()
d64=np.arange(64)[:,None]-np.arange(64)[None,:]
dd=off[:,None,:]-off[None,:,:]
Gs={t:[] for t in ("xx","xy","yy")}
Is={t:[] for t in ("xx","xy","yy")}
for c,a in enumerate((alpha,alpha+.5,alpha+.5)):
    if c==2:
        for t in Gs:
            Gs[t].append(Gs[t][-1].copy())
            Is[t].append(Is[t][-1].copy())
        continue
    P=(r2+float(pr["soft_cutoff"])**2)**(-a/2)*np.exp(-float(pr["optical_smoothing"])*r2)
    corr=np.fft.ifft2(P).real
    norm=corr[0,0]; corr/=norm
    C=corr[d64[:,None,:,None]%Nf,d64[None,:,None,:]%Nf]
    def gram(A):
        M=A.reshape(4096,4096)
        return np.einsum("p,pij->ij",pw,M[ii[:,:,None],ii[:,None,:]]*mask)
    Gs["xx"].append(gram(C))
    Cxy=convolve1d(convolve1d(C,b,axis=2,mode="mirror"),b,axis=3,mode="mirror")
    Gs["xy"].append(gram(Cxy)); del C
    Cyy=convolve1d(convolve1d(Cxy,b,axis=0,mode="mirror"),b,axis=1,mode="mirror")
    Gs["yy"].append(gram(Cyy)); del Cxy,Cyy
    B=np.cos(f[:,None]*np.arange(-5,6))@b
    for t,sp in (("xx",P),("xy",P*B[:,None]*B[None,:]),("yy",P*(B[:,None]*B[None,:])**2)):
        corr=np.fft.ifft2(sp).real/norm
        Is[t].append(corr[dd[:,:,0]%Nf,dd[:,:,1]%Nf])
scales=[1+2*rho,1-rho,1-rho]
C={t:block_diag(*[s*g for s,g in zip(scales,Gs[t])]) for t in Gs}
CI={t:block_diag(*[s*g for s,g in zip(scales,Is[t])]) for t in Is}
K=np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,45)
def root(A,p):
    d,u=np.linalg.eigh((A+A.T)/2)
    return (u*np.maximum(d,1e-14)**p)@u.T
Yih=root(C["yy"],-.5)
A=block_diag(*[np.ones((1,15)) for _ in range(3)])
E=Yih@A.T
N=null_space(E.T)
U0=(K@A.T)@np.linalg.pinv(E)
M=K@C["xy"]@Yih@N
S=K@C["xx"]@K.T
R=S-U0@U0.T
g=np.sqrt(np.diag(R)/np.sum(M*M,axis=1))
Zgain=g[:,None]*M
H=np.diag(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
out={"Q":Q,**{"C"+t:C[t] for t in C},**{"I"+t:CI[t] for t in CI}}
names=["gain","joint_half","joint_full"]
for t,name in zip((0.,.5,1.),names):
    Rt=(1-t)*(Zgain@Zgain.T)+t*R
    Rh=root(Rt,.5)
    u,sv,vt=np.linalg.svd(Rh@H@M,full_matrices=False)
    V=(U0+(Rh@u@vt)@N.T)@Yih
    rgb=np.einsum("rc,orhw->ochw",Q,V.reshape(32,3,3,5))
    cand={k:z[k].astype(np.float64) for k in z.files if k!="cam_blur"}
    cand["conv1_w"]=rgb
    np.savez("/work/candidate_"+name+".npz",**cand)
    out[name]=rgb
    print("\n",name,"norm multiplier",np.linalg.norm(V)/np.linalg.norm(K),
          "maximum RGB coefficient",abs(rgb).max(),
          "DC error",abs(V@A.T-K@A.T).max())
    for label,Cm in (("path-weighted",C),("interior",CI)):
        SS=K@Cm["xx"]@K.T; FF=V@Cm["yy"]@V.T
        XX=K@Cm["xy"]@V.T
        align=np.diag(XX)/np.sqrt(np.diag(SS)*np.diag(FF))
        relerr=np.sqrt(np.trace(H@(SS+FF-XX-XX.T))/np.trace(H@SS))
        print(label,"operator error",relerr,"covariance discrepancy",np.linalg.norm(FF-SS)/np.linalg.norm(SS))
        print("  alignment min/median:",np.min(align),np.median(align),
              "norm ratio min/max:",np.sqrt(np.diag(FF)/np.diag(SS))[[np.argmin(np.diag(FF)/np.diag(SS)),np.argmax(np.diag(FF)/np.diag(SS))]])
    print("Marginal correction factors:",np.round(g,3))
np.savez("/work/final_filter_designs.npz",**out)
