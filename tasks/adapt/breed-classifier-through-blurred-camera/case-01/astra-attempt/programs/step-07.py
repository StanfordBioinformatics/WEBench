# WHY: Construct conv1 norm calibration and a regularized conv2 correction using only kernel products.
# No input images, network outputs, or hidden activations are computed.
import numpy as np, sys
sys.path.insert(0,"/work")
from operator_design import transform
z=np.load("/work/source_weights.npz")
p=np.load("/work/normalization_prior.npz")
k=z["conv1_w"]; kp=p["k"].copy()
cov=p["cov"]; alpha=float(p["alpha"]); scale=p["scale"]
# Estimate the RGB mean from folded biases and average valid kernel supports.
vy=np.array([31/32,1,1]); vx=np.array([31/32,31/32,1,1,31/32])
ds=np.einsum("oiyx,y,x->oi",k,vy,vx)
coef=np.linalg.lstsq(np.column_stack([ds,np.ones(32)]),z["conv1_b"],rcond=None)[0]
mu=-coef[:3]
kp*=scale[:,None,None,None]
dp=np.einsum("oiyx,y,x->oi",kp,vy,vx)
bp=z["conv1_b"]+(ds-dp)@mu
N=128; f=np.fft.fftfreq(N)*2*np.pi
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
S=(r2+(2*np.pi/64)**2)**(-alpha/2); S/=S.sum()
def basis(shape,spacing):
    yy,xx=np.meshgrid(np.arange(shape[0])-shape[0]//2,np.arange(shape[1])-shape[1]//2,indexing="ij")
    return np.exp(1j*spacing*(fy.ravel()[:,None]*yy.ravel()[None,:]+fx.ravel()[:,None]*xx.ravel()[None,:]))
B1=basis((3,5),1)
F=np.einsum("fa,oca->ocf",B1,k.reshape(32,3,15))
Fp=np.einsum("fa,oca->ocf",B1,kp.reshape(32,3,15))
bf=np.cos(f[:,None]*np.arange(-5,6)[None,:])@z["cam_blur"]
BF=(bf[:,None]*bf[None,:]).ravel()
Fp*=BF[None,None,:]
P=np.einsum("oif,ij,ojf->of",F.conj(),cov,F).real
Pp=np.einsum("oif,ij,ojf->of",Fp.conj(),cov,Fp).real
Pc=np.einsum("oif,ij,ojf->of",Fp.conj(),cov,F)
B2=basis((5,3),2)
L=z["conv2_w"].reshape(64,32,15)
Lp=L.copy()
Qall=[]; Gall=[]; Hall=[]; Tall=[]
penalty=0.5
for j in range(32):
    def gram(v):
        return (B2.conj().T@((S.ravel()*v)[:,None]*B2)).real
    G=gram(Pp[j]); H=gram(Pc[j]); Q=gram(P[j])
    # A mixture of the source-path norm and an isotropic coefficient penalty
    # protects against unmodeled nonlinear and boundary effects.
    R=penalty*(0.5*Q+0.5*np.eye(15)*np.trace(Q)/15)
    T=np.linalg.solve(G+R,H+R)
    ones=np.ones((15,1)); u=np.linalg.solve(G+R,ones)
    T+=u@((ones.T-ones.T@T)/(ones.T@u))
    Lp[:,j]=L[:,j]@T.T
    Qall.append(Q); Gall.append(G); Hall.append(H); Tall.append(T)
    e=np.einsum("oa,ab,ob->",L[:,j],Q,L[:,j])
    def err(l):
        return (np.einsum("oa,ab,ob->",l,G,l)-2*np.einsum("oa,ab,ob->",l,H,L[:,j])+e)/e
    print(j,"conv2 norm factor",round(float(np.linalg.norm(Lp[:,j])/np.linalg.norm(L[:,j])),3),
          "relative coefficient change",round(float(np.linalg.norm(Lp[:,j]-L[:,j])/np.linalg.norm(L[:,j])),3),
          "path error before/after",round(float(err(L[:,j])),4),round(float(err(Lp[:,j])),4))
ans={key:z[key].copy() for key in z.files if key!="cam_blur"}
ans["conv1_w"]=kp; ans["conv1_b"]=bp; ans["conv2_w"]=Lp.reshape(z["conv2_w"].shape)
np.savez("/work/analytic_two_layer.npz",**ans)
ans["conv2_w"]=z["conv2_w"]
np.savez("/work/analytic_first_layer.npz",**ans)
np.savez("/work/path_coefficients.npz",G=np.array(Gall),H=np.array(Hall),Q=np.array(Qall),T=np.array(Tall))
print("overall conv2 relative change",np.linalg.norm(Lp-L)/np.linalg.norm(L))
print("conv1 max magnitude",np.abs(kp).max(),"conv1 bias max change",np.abs(bp-z["conv1_b"]).max())
