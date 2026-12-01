# WHY: Account for finite-image boundaries in a weight-only blur-operator projection.
import numpy as np
A = np.load("/work/source_arrays.npz")
Z = np.load("/work/analytic_design.npz")
n, size = 256, 64
omega = 2*np.pi*np.fft.fftfreq(n)
spec = 1/(omega[:,None]**2+omega[None,:]**2+(2*np.pi/64)**2)
spec /= spec.sum()
lam,U = np.linalg.eigh(spec)
keep = lam > lam.max()*1e-13
lam,U = lam[keep],U[:,keep]
print("separable covariance terms:",len(lam))

Blur = np.zeros((size,size))
for i in range(size):
    for tap,k in zip(range(-5,6),A["cam_blur"]):
        j = i+tap
        if j < 0: j = -j
        if j >= size: j = 2*size-2-j
        Blur[i,j] += k
assert np.max(np.abs(Blur.sum(1)-1)) < 1e-12
centers = np.arange(0,size,2)
oh,ow = np.arange(-1,2),np.arange(-2,3)
def patch_average(C, offsets):
    ids = centers[:,None]+offsets[None,:]
    valid = (ids>=0)&(ids<size)
    ix = np.clip(ids,0,size-1)
    return np.mean(C[ix[:,:,None],ix[:,None,:]]*
                   valid[:,:,None]*valid[:,None,:],axis=0)

P,Q,R = (np.zeros((15,15)) for _ in range(3))
for eig,vec in zip(lam,U.T):
    cor = np.fft.ifft(vec).real*n
    C1 = cor[(np.arange(size)[:,None]-np.arange(size)[None,:])%n]
    BC = Blur@C1
    BCB = BC@Blur.T
    P += eig*np.kron(patch_average(C1,oh),patch_average(C1,ow))
    Q += eig*np.kron(patch_average(BCB,oh),patch_average(BCB,ow))
    R += eig*np.kron(patch_average(BC,oh),patch_average(BC,ow))
P=(P+P.T)/2
Q=(Q+Q.T)/2

c=np.ones(15)
K=np.block([[Q,c[:,None]],[c[None,:],np.zeros((1,1))]])
D=np.linalg.solve(K,np.vstack((R,c[None,:])))[:15]
w=A["conv1_w"].reshape(32,3,15)
wd=np.einsum("ij,ocj->oci",D,w)
Ccol=Z["C"]
def energy(a,T,b):
    return np.einsum("oci,cd,ij,odj->o",a,Ccol,T,b)
Es=energy(w,P,w)
Ed=energy(wd,Q,wd)
cross=energy(wd,R,w)
base=np.linalg.solve(Q,c)
base/=c@base
wd0=w.sum(2)[:,:,None]*base[None,None,:]
v=wd-wd0
E0=energy(wd0,Q,wd0)
Ev=energy(v,Q,v)
alpha=np.sqrt(np.maximum(Es-E0,0)/Ev)
we=wd0+alpha[:,None,None]*v
print("per-filter: projected/source norm, correlation, energy correction")
for j in range(32):
    print(j,round(float(np.sqrt(Ed[j]/Es[j])),4),
          round(float(cross[j]/np.sqrt(Es[j]*Ed[j])),4),
          round(float(alpha[j]),4))
print("coefficient norms, source/projected/equalized:",
      np.linalg.norm(w),np.linalg.norm(wd),np.linalg.norm(we))
print("max deblur coefficient:",np.max(np.abs(we)))
for label,ww in [("interior design",Z["w_equalized"]),
                 ("boundary-aware projection",wd),
                 ("boundary-aware equalized",we)]:
    err=energy(ww,Q,ww)-2*energy(ww,R,w)+Es
    print(label,"relative weighted operator error",float(err.sum()/Es.sum()),
          "per-filter range",float((err/Es).min()),float((err/Es).max()))
np.savez("/work/boundary_design.npz",P=P,Q=Q,R=R,D=D,
         w_projected=wd,w_equalized=we,alpha=alpha)
