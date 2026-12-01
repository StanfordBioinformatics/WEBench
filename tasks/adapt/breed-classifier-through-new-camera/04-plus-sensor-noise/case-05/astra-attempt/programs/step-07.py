# WHY: Construct finite-image camera operator Gram matrices and solve regularized inverse problems on kernel tensors only.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/source_arrays.npz")
cal=np.load("/work/camera_linearization.npz")
N=256
w=2*np.pi*np.fft.fftfreq(N)
L=4*np.sin(w[:,None]/2)**2+4*np.sin(w[None,:]/2)**2
Sl=(.05**2+L)**(-1.4)*np.exp(-.25*L); Sl/=Sl.mean()
Sc=(.08**2+L)**(-1.5)*np.exp(-.25*L); Sc/=Sc.mean()
blur=z["cam_blur"]
vl=float(cal["luma_variance"]); vc=float(cal["chroma_variance"])
A=z["cam_gain"][0]*z["cam_mix"]
T=np.diag(cal["slope"])@A
mu=cal["mu"]; cc=cal["intercept"]; ym=T@mu+cc

def axis_grams(taps):
    center=2*np.arange(32)
    pos=center[:,None]+np.asarray(taps)[None,:]
    valid=(pos>=0)&(pos<64)
    ext=pos[:,:,None]+np.arange(-5,6)[None,None,:]
    ext=np.mod(ext,126)
    ext=np.where(ext>63,126-ext,ext)
    F=(np.exp(1j*w[:,None,None,None]*(ext-center[:,None,None])[None,...])
       *blur[None,None,None,:]).sum(axis=-1)*valid[None,...]
    U=np.exp(1j*w[:,None,None]*np.asarray(taps)[None,None,:])*valid[None,...]
    def gram(X,Y):
        return np.einsum("nqt,nqs->nts",X,Y.conj(),optimize=True)/32
    return {"bb":gram(F,F),"sb":gram(U,F),"ss":gram(U,U)},valid.mean(axis=0)

gh,vh=axis_grams(np.arange(-1,2))
gw,vw=axis_grams(np.arange(-2,3))
def spatial(S,kind):
    R=np.einsum("ij,iab,jcd->acbd",S,gh[kind],gw[kind],optimize=True).real/(N*N)
    return R.reshape(15,15)
R={}
for name,S in [("l",Sl),("c",Sc)]:
    for kind in ["bb","sb","ss"]:
        R[name+kind]=spatial(S,kind)
valid=np.outer(vh,vw).ravel()
Cl=vl*np.ones((3,3)); Cc=vc*np.eye(3)
G=np.kron(T@Cl@T.T,R["lbb"])+np.kron(T@Cc@T.T,R["cbb"])
G+=np.kron(np.diag(cal["noise"]),np.diag(valid))
X=np.kron(Cl@T.T,R["lsb"])+np.kron(Cc@T.T,R["csb"])
P=np.kron(Cl,R["lss"])+np.kron(Cc,R["css"])

# Moment-based curvature covariance: componentwise square of the linear sensor covariance.
H=np.cos(w[:,None]*np.arange(-5,6)[None,:])@blur
B=H[:,None]*H[None,:]
vbl=np.mean(Sl*B*B); vbc=np.mean(Sc*B*B)
Al=A@Cl@A.T; Ac=A@Cc@A.T
qvar=np.diag(Al*vbl+Ac*vbc)
curv=-np.sqrt(cal["nonlinear"]/(2*qvar*qvar))
C2=2*np.outer(curv,curv)
Gnl=(np.kron(C2*(Al*Al),R["lbb"]**2)
     +np.kron(C2*(2*Al*Ac),R["lbb"]*R["cbb"])
     +np.kron(C2*(Ac*Ac),R["cbb"]**2))
# Correct average validity, so a missing padded tap contributes no noise.
vv=np.sqrt(np.outer(valid,valid))
Gnl/=np.kron(np.ones((3,3)),np.maximum(vv,1e-12))

K=z["conv1_w"].reshape(32,45)
dc=z["conv1_w"].sum(axis=(2,3))
C0=np.repeat(T,15,axis=0)  # row order is observed channel, then spatial position
base_names=[k for k in z.files if not k.startswith("cam_")]
def save_candidate(name,J):
    ans={k:z[k].astype(np.float64).copy() for k in base_names}
    ans["conv1_w"]=J.reshape(32,3,3,5)
    kd=(K.reshape(32,3,15)*valid).sum(axis=-1)
    jd=(J.reshape(32,3,15)*valid).sum(axis=-1)
    ans["conv1_b"]=z["conv1_b"]+kd@mu-jd@ym
    np.savez("/work/"+name+".npz",**ans)

target_energy=np.einsum("oi,ij,oj->o",K,P,K)
for strength in [0.,1.]:
    GG=G+strength*Gnl
    J=solve(GG,(K@X).T,assume_a="pos").T
    for constrained in [False,True]:
        JJ=J.copy()
        if constrained:
            Q=solve(GG,C0,assume_a="pos")
            JJ+=(dc-JJ@C0)@np.linalg.inv(C0.T@Q)@Q.T
        name=f"inverse_nl{int(strength)}_dc{int(constrained)}"
        save_candidate(name,JJ)
        obs_energy=np.einsum("oi,ij,oj->o",JJ,GG,JJ)
        alignment=np.einsum("oi,ij,oj->o",K,X,JJ)
        error=target_energy+obs_energy-2*alignment
        relative_dc=np.linalg.norm(JJ@C0-dc)/np.linalg.norm(dc)
        print(name,"kernel norm",np.linalg.norm(JJ),
              "DC relative discrepancy",relative_dc)
        print("  norm ratios:",np.round(np.sqrt(obs_energy/target_energy),3))
        print("  weighted relative operator errors:",
              np.round(np.sqrt(error/target_energy),3))
np.savez("/work/operator_grams.npz",G=G,Gnl=Gnl,X=X,P=P,valid=valid,T=T,
         target_energy=target_energy)
