# WHY: Compare constrained projections and norm correction entirely in kernel space, including padding and alternative constraints.
import numpy as np
D=np.load("/work/source_weights.npz")
G=np.load("/work/kernel_geometry.npz")
w=D["conv1_w"].reshape(32,3,15)
pos=G["pos"]; mask=G["padding_mask"]
keep=np.flatnonzero(np.abs(pos[:,1])<=1)
J=np.eye(15)[:,keep]
delta=pos[:,None,:]-pos[None,:,:]
n=256
f=2*np.pi*np.fft.fftfreq(n)
lap=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
rho=.95
color=rho*np.ones((3,3))+(1-rho)*np.eye(3)
spectrum=(lap+(1/16)**2)**(-1.6)*np.exp(-.4**2*lap)
r=np.fft.ifft2(spectrum).real
C=r[delta[:,:,0]%n,delta[:,:,1]%n]/r[0,0]
np.set_printoptions(precision=4,suppress=True,linewidth=150)

def en(a, C):
    return np.einsum("oci,cd,ij,odj->o",a,color,C,a)
def embed(v):
    return np.einsum("ij,ocj->oci",J,v)
def project(Cfit, row_sums=False):
    A=Cfit[np.ix_(keep,keep)]
    B=Cfit[np.ix_(keep,np.arange(15))]
    if row_sums:
        L=np.kron(np.eye(3),np.ones((1,3)))
        S=np.kron(np.eye(3),np.ones((1,5)))
    else:
        L=np.ones((1,9)); S=np.ones((1,15))
    U=np.linalg.solve(A,L.T)
    U=U@np.linalg.inv(L@U)
    T=np.linalg.solve(A,B)
    T+=U@(S-L@T)
    return np.einsum("ij,ocj->oci",T,w),T

def normalized(v,Cnorm):
    A=Cnorm[np.ix_(keep,keep)]
    u=np.linalg.solve(A,np.ones(9)); u/=u.sum()
    base=w.sum(2)[:,:,None]*u
    p=v-base
    E=en(w,Cnorm); Eb=en(embed(base),Cnorm); Ep=en(embed(p),Cnorm)
    gain=np.sqrt(np.maximum(E-Eb,0)/np.maximum(Ep,1e-14))
    return base+gain[:,None,None]*p,gain,u

crop=w[:,:,keep]
fold=crop.copy().reshape(32,3,3,3)
ww=w.reshape(32,3,3,5)
fold[:,:,:,0]+=ww[:,:,:,0]; fold[:,:,:,2]+=ww[:,:,:,4]
variants={"fold":fold.reshape(32,3,9)}
for use_pad in [False,True]:
    Cm=C*mask if use_pad else C
    for row in [False,True]:
        name=("padded" if use_pad else "interior")+("_rows" if row else "_sum")
        v,T=project(Cm,row)
        vn,g,u=normalized(v,Cm)
        variants[name]=v
        variants[name+"_norm"]=vn
        print("\n",name)
        print("outer middle-row projection:\n",T[:,5].reshape(3,3))
        print("norm correction gains:",g)
        print("DC base:\n",u.reshape(3,3))

print("\nRelative squared kernel errors and spectral Gram errors:")
for name,v in variants.items():
    a=embed(v)
    errs=[]
    for Cm in [C,C*mask]:
        E=en(w,Cm); Ev=en(a,Cm)
        err=en(w-a,Cm)
        H=np.einsum("oci,cd,ij,pdj->op",w,color,Cm,w)
        Ht=np.einsum("oci,cd,ij,pdj->op",a,color,Cm,a)
        errs.extend([float(np.mean(err/E)),float(np.mean(np.sqrt(Ev/E))),
                     float(np.linalg.norm(Ht-H)/np.linalg.norm(H))])
    print(name, np.round(errs,4))
