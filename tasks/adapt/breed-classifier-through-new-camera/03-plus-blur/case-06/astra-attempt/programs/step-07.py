# WHY: Apply a weight-space inverse-camera operator to conv1, accounting for padding and analytic response curvature; no network is run.
import numpy as np
from scipy.special import ive
z=np.load("/work/source_weights.npz")
s=np.load("/work/spatial_operators.npz")
c=np.load("/work/camera_linear_design.npz")
N=64; centers=np.arange(0,N,2); B=s["B"]; ts=s["ts"]
d=abs(np.arange(N)[:,None]-np.arange(N)[None,:])
offsets=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
cy,cx=np.meshgrid(centers,centers,indexing="ij")
ys=cy.reshape(-1,1)+offsets[:,0]; xs=cx.reshape(-1,1)+offsets[:,1]
valid=(ys>=0)&(ys<N)&(xs>=0)&(xs<N)
ys=np.clip(ys,0,N-1); xs=np.clip(xs,0,N-1)
mask=valid[:,:,None]*valid[:,None,:]
def spatial_matrices(alpha):
    q=np.exp(alpha*np.log(ts)-float(c["cut"])**2*ts)*ive(0,2*ts)**2
    q/=q.sum()
    Hpos=np.zeros((1024,15,15))
    K=np.zeros((15,15)); G=K.copy()
    for t,qq in zip(ts,q):
        if qq<1e-14: continue
        R=ive(d,2*t)/ive(0,2*t)
        BB=B@R@B.T; BP=B@R
        hh=BB[ys[:,:,None],ys[:,None,:]]*BB[xs[:,:,None],xs[:,None,:]]
        kk=BP[ys[:,:,None],ys[:,None,:]]*BP[xs[:,:,None],xs[:,None,:]]
        gg=R[ys[:,:,None],ys[:,None,:]]*R[xs[:,:,None],xs[:,None,:]]
        Hpos+=qq*hh*mask
        K+=qq*np.mean(kk*mask,axis=0)
        G+=qq*np.mean(gg*mask,axis=0)
    return Hpos,K,G
Hlpos,Kl,Gl=spatial_matrices(float(c["al"]))
Hcpos,Kc,Gc=spatial_matrices(float(c["ac"]))
Hl=Hlpos.mean(0); Hc=Hcpos.mean(0)
Hll=np.mean(Hlpos**2,axis=0)
Hlc=np.mean(Hlpos*Hcpos,axis=0)
Hcc=np.mean(Hcpos**2,axis=0)
M=z["cam_gain"][0]*z["cam_mix"]
P=np.eye(3)-np.ones((3,3))/3
Cl=float(c["vl"])*np.ones((3,3)); Cc=float(c["vc"])*P
Tl=M@Cl@M.T; Tc=M@Cc@M.T
J=np.diag(c["slope"])
Dn=np.diag(np.sqrt(c["residual"])/np.diag(c["V"]))
Hlinear=np.kron(J@Tl@J,Hl)+np.kron(J@Tc@J,Hc)
Hnonlinear=(np.kron(Dn@(Tl*Tl)@Dn,Hll)
            +2*np.kron(Dn@(Tl*Tc)@Dn,Hlc)
            +np.kron(Dn@(Tc*Tc)@Dn,Hcc))
Klinear=np.kron(J@M@Cl,Kl)+np.kron(J@M@Cc,Kc)
Glinear=np.kron(Cl,Gl)+np.kron(Cc,Gc)
mu=c["mu"]; nu=c["nu"]
avgmask=valid.mean(0); maskgram=valid.astype(float).T@valid.astype(float)/1024
m_source=np.kron(mu,avgmask); m_camera=np.kron(nu,avgmask)
Hmean=np.kron(np.outer(nu,nu),maskgram)-np.outer(m_camera,m_camera)
Kmean=np.kron(np.outer(nu,mu),maskgram)-np.outer(m_camera,m_source)
Gmean=np.kron(np.outer(mu,mu),maskgram)-np.outer(m_source,m_source)
H=Hlinear+Hnonlinear+Hmean
K=Klinear+Kmean
G=Glinear+Gmean
H=(H+H.T)/2; G=(G+G.T)/2
eigen=np.linalg.eigvalsh(H)
# Tiny numerical stabilization, far below the smallest meaningful covariance scale.
ridge=max(0.,eigen[-1]*1e-12-eigen[0])
R=np.linalg.solve(H+ridge*np.eye(45),K)
orig=z["conv1_w"].reshape(32,45).T
new=R@orig
bias=z["conv1_b"]+m_source@orig-m_camera@new
keys=[k for k in z.files if not k.startswith("cam_")]
answer={k:np.array(z[k],dtype=np.float64) for k in keys}
answer["conv1_w"]=new.T.reshape(32,3,3,5)
answer["conv1_b"]=bias
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_operator_diagnostics.npz",H=H,K=K,G=G,R=R,
         Hlinear=Hlinear,Hnonlinear=Hnonlinear,m_source=m_source,m_camera=m_camera)
E=np.sum(orig*(G@orig),axis=0)
Ea=np.sum(new*(H@new),axis=0)
cross=np.sum(new*(K@orig),axis=0)
err=E-2*cross+Ea
print("operator condition",eigen[-1]/eigen[0],"ridge",ridge)
print("conv1 coefficient norm ratio",np.linalg.norm(new)/np.linalg.norm(orig))
print("conv1 max coefficient",abs(new).max(),"bias range",bias.min(),bias.max())
print("relative weighted operator error",err.sum()/E.sum())
print("filter relative errors:",np.round(err/E,4))
print("unchanged arrays:",[k for k in keys if np.array_equal(answer[k],z[k])])
print("written /work/answer.npz")
