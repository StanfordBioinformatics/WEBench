# WHY: Construct a regularized camera inverse from optical/noise equations and weight tensors, not network behavior.
import numpy as np
S=np.load("/work/source_weights.npz")
P=np.load("/work/camera_projection.npz")
M=P["M"]; F=np.linalg.inv(M); offset=P["offset"]
freq=P["freq"]; metric=P["metric"]
fy,fx=np.meshgrid(freq,freq,indexing="ij")
tap=np.arange(-5,6)
blur=(np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*tap[:,None,None]*fy))*
      np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*tap[:,None,None]*fx))).real
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-1,2),indexing="ij")
basis=np.exp(1j*(yy.ravel()[:,None,None]*fy+xx.ravel()[:,None,None]*fx))
oy,ox=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
ob=np.exp(1j*(oy.ravel()[:,None,None]*fy+ox.ravel()[:,None,None]*fx))
old=np.einsum("oik,kyx->oiyx",S["conv1_w"].reshape(32,3,15),ob)
design=basis*blur[None]
H=np.einsum("kyx,lyx,yx->kl",design.conj(),design,metric).real
R=np.einsum("kyx,oiyx,yx->oik",design.conj(),old,metric).real

# Fixed RGB metric and physical noise penalty.
C=.8*np.ones((3,3))+.2*np.eye(3)
sig2=S["cam_noise"][0]**2+.5*S["cam_noise"][1]**2
gamma=S["cam_gamma"]
noisevar=(4*gamma*.5**(gamma-1))**2*sig2 + (4/255)**2/12
N=np.diag(noisevar)
normal=np.kron(F@C@F.T,H)+np.kron(N,np.eye(9))
rhs=np.einsum("oik,ij->ojk",R,C@F.T).reshape(32,27)
constraint=np.kron(np.eye(3),np.ones((1,9)))
KKT=np.block([[normal,constraint.T],[constraint,np.zeros((3,3))]])
dc=S["conv1_w"].sum((2,3))@M
solution=np.linalg.solve(KKT,np.concatenate([rhs,dc],axis=1).T).T[:,:27]
cw=solution.reshape(32,3,3,3)
cb=S["conv1_b"]+S["conv1_w"].sum((2,3))@offset
g=solution@solution.T
norm=np.sqrt(np.diag(g)); cosine=g/np.outer(norm,norm); np.fill_diagonal(cosine,-1)
print("Camera-coordinate noise variance",noisevar)
print("Regularized kernel norm quantiles",np.quantile(norm,[0,.25,.5,.75,1]))
print("Nearest kernel cosine quantiles",np.quantile(cosine.max(1),[0,.25,.5,.75,1]))
print("DC-constraint maximum error",np.max(np.abs(cw.sum((2,3))-dc)))
print("Kernel noise-gain RMS quantiles",
      np.quantile(np.sqrt(np.einsum("oiyx,i,oiyx->o",cw,noisevar,cw)),[0,.25,.5,.75,1]))
np.savez("/work/camera_regularized.npz",w=cw,b=cb,M=M,offset=offset,noisevar=noisevar)
