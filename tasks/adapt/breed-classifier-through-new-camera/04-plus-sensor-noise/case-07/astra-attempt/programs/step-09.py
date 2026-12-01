# WHY: Construct the submitted architecture by an analytic, boundary-aware camera-operator correction of the first convolution only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_arrays.npz")
M=np.load("/work/boundary_metric.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
basis=M["basis"]; mu=M["mean"]
alpha,extra,lr1,lr2,ll=M["params"]
eig=np.exp(ll)*np.array([1,np.exp(lr1),np.exp(lr2)])
N=128
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
rho=.08**2+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
Sl=rho**(-alpha/2); Sl/=Sl.mean()
Sc=rho**(-(alpha+extra)/2); Sc/=Sc.mean()
spectra=[Sl,Sc,Sc]
blur=D["cam_blur"]; taps=np.arange(-5,6)
def reflect(q):
    z=np.mod(q,126)
    return np.where(z<=63,z,126-z)
def axis_operators(offsets):
    pos=2*np.arange(32)[:,None]+np.asarray(offsets)[None,:]
    valid=(pos>=0)&(pos<64)
    raw=np.exp(1j*pos[:,:,None]*freq[None,None,:])*valid[:,:,None]
    blurred=np.zeros_like(raw)
    for t,b in zip(taps,blur):
        blurred+=b*np.exp(1j*reflect(pos+t)[:,:,None]*freq[None,None,:])
    blurred*=valid[:,:,None]
    def cov(a,b):
        return np.einsum("pif,pjf->ijf",a,np.conj(b))/32
    return cov(raw,raw),cov(raw,blurred),cov(blurred,blurred)
H=axis_operators([-1,0,1]); V=axis_operators([-2,-1,0,1,2])
def spatial_cov(S,a,b):
    z=np.einsum("ijy,yx,klx->ikjl",a,S,b,optimize=True).real/(N*N)
    return z.reshape(15,15)
C00=[]; C0b=[]; Cbb=[]
for e,S in zip(eig,spectra):
    C00.append(e*spatial_cov(S,H[0],V[0]))
    C0b.append(e*spatial_cov(S,H[1],V[1]))
    Cbb.append(e*spatial_cov(S,H[2],V[2]))
valid=M["valid"].reshape(-1)
masks=M["masks"].reshape(6,15); probs=M["probs"]
validpair=np.einsum("s,si,sj->ij",probs,masks,masks)
vmask=validpair-np.outer(valid,valid)
# Analytic average sensor moments, with a bounded beta marginal on its known range.
Cblur_rgb=sum(np.outer(basis[a],basis[a])*np.trace(Cbb[a])/valid.sum() for a in range(3))
A=D["cam_gain"][0]*D["cam_mix"]; gam=D["cam_gamma"]
umean=.5+.25*A@mu
uvar=np.diag(A@Cblur_rgb@A.T)/16
r=A.sum(axis=1); lo=.5-.5*r
hn,hw=roots_hermitenorm(40); hw/=hw.sum()
means=[]; slopes=[]; noise=[]; residual=[]
for c in range(3):
    mt=(umean[c]-lo[c])/r[c]; vt=uvar[c]/r[c]**2
    conc=mt*(1-mt)/vt-1
    aa=mt*conc; bb=(1-mt)*conc
    z,p=roots_jacobi(224,bb-1,aa-1); p/=p.sum()
    u=lo[c]+r[c]*(z+1)/2
    sig=np.sqrt(D["cam_noise"][0]**2+D["cam_noise"][1]**2*u)
    v=np.clip(u[:,None]+sig[:,None]*hn,0,1)
    ys=2*((2*v)**gam[c]-1)
    ym=ys@hw; mn=p@ym
    nv=p@np.maximum((ys*ys)@hw-ym*ym,0)
    slope=(p@(4*(u-umean[c])*(ym-mn)))/(16*uvar[c])
    rv=max(p@((ym-mn)**2)-slope*slope*16*uvar[c],0)
    means.append(mn); slopes.append(slope); noise.append(nv); residual.append(rv)
means=np.array(means); slopes=np.array(slopes)
noise=np.array(noise); residual=np.array(residual)
J=np.diag(slopes)@A
Cpp=np.zeros((45,45)); Cpy=np.zeros_like(Cpp); Cyy=np.zeros_like(Cpp)
for a in range(3):
    v=basis[a]; jv=J@v
    Cpp+=np.kron(np.outer(v,v),C00[a])
    Cpy+=np.kron(np.outer(v,jv),C0b[a])
    Cyy+=np.kron(np.outer(jv,jv),Cbb[a])
hb=np.cos(freq[:,None]*taps)@blur
B=hb[:,None]*hb[None,:]
Rl=np.fft.ifft2(Sl*B*B).real
pos=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
dh=(pos[:,0,None]-pos[None,:,0])%N
dw=(pos[:,1,None]-pos[None,:,1])%N
Rg=(Rl[dh,dw]/Rl[0,0])**2*validpair
Cyy+=np.kron(np.outer(np.sqrt(residual),np.sqrt(residual)),Rg)
Nmat=np.kron(np.diag(noise),np.diag(valid))
Cyy+=Nmat
Cpp+=np.kron(np.outer(mu,mu),vmask)
Cpy+=np.kron(np.outer(mu,means),vmask)
Cyy+=np.kron(np.outer(means,means),vmask)
T=np.linalg.solve(Cyy,Cpy.T).T
raw=k@T
source_energy=np.einsum("oi,ij,oj->o",k,Cpp,k)
new_energy=np.einsum("oi,ij,oj->o",raw,Cyy,raw)
gain=np.sqrt(source_energy/new_energy)
new=raw*gain[:,None]
mp=np.kron(mu,valid); my=np.kron(means,valid)
bias=D["conv1_b"]+k@mp-new@my
names=[s for s in D.files if not s.startswith("cam_")]
candidate={s:np.array(D[s],dtype=np.float64) for s in names}
candidate["conv1_w"]=new.reshape(K.shape).astype(np.float64)
candidate["conv1_b"]=bias.astype(np.float64)
np.savez("/work/analytic_border.npz",**candidate)
np.savez("/work/boundary_design.npz",Cpp=Cpp,Cpy=Cpy,Cyy=Cyy,noise_matrix=Nmat,
         gain=gain,source_energy=source_energy,new_energy=new_energy,
         source_mean=mu,camera_mean=means,J=J,valid=valid,
         mean_source_vector=mp,mean_camera_vector=my,raw_kernel=raw.reshape(K.shape))
print("Camera mean:",means,"effective slopes:",slopes)
print("Operator alignments:",np.round(1/gain,3))
print("Equal-energy gains:",np.round(gain,3))
print("Noise energy fractions:",np.round(np.einsum("oi,ij,oj->o",raw,Nmat,raw)/new_energy,3))
print("Corrected conv1 weight range:",new.min(),new.max())
print("Corrected conv1 biases:",np.round(bias,3))
print("Covariance minimum eigenvalues:",np.linalg.eigvalsh(Cpp).min(),np.linalg.eigvalsh(Cyy).min())
print("Candidate saved: /work/analytic_border.npz")
