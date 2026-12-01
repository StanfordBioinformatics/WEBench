# WHY: Construct and inspect a constrained spectral projection of the supplied kernels.
# All reported errors and energies are quadratic functions of weights, not network measurements.
import numpy as np
w=np.asarray(W["conv1_w"],dtype=np.float64)
b=np.asarray(W["conv1_b"],dtype=np.float64)
p=np.load("/work/spectral_metric_estimates.npz")["folded_0.06"]
alpha,blur,lr,lg,corr,scale=p
rb,gg=np.exp(lr),np.exp(lg)
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
N=512
f=2*np.pi*np.fft.fftfreq(N)
ky,kx=np.meshgrid(f,f,indexing="ij")
lap=4*np.sin(ky/2)**2+4*np.sin(kx/2)**2
rad2=ky*ky+kx*kx
def spatial(a,bl):
    ps=(.06**2+lap)**(-a/2)*np.exp(-bl*bl*rad2)
    cv=np.fft.ifft2(ps).real
    cv/=cv[0,0]
    return cv[dy%N,dx%N]
Kl=spatial(alpha,blur)
Kc=spatial(alpha+.4,blur+.15)
Cm=np.array([[rb,corr*np.sqrt(rb*gg)],[corr*np.sqrt(rb*gg),gg]])
Ql=(3-rb-gg)*np.outer(basis[0],basis[0])
Qc=basis[1:].T@Cm@basis[1:]
Cint=np.kron(Ql,Kl)+np.kron(Qc,Kc)
centres=2*np.arange(32)
vy=(centres[:,None]+coords[None,:,0]>=0)&(centres[:,None]+coords[None,:,0]<64)
vx=(centres[:,None]+coords[None,:,1]>=0)&(centres[:,None]+coords[None,:,1]<64)
mask=(vy.astype(float).T@vy/32)*(vx.astype(float).T@vx/32)
Cs=Cint*np.tile(mask,(3,3))
idx=np.array([c*15+y*5+x for c in range(3) for y in range(3) for x in range(1,4)])
Ct=Cs[np.ix_(idx,idx)]
Cts=Cs[idx]
As=np.kron(np.eye(3),np.ones((1,15)))
At=np.kron(np.eye(3),np.ones((1,9)))
F=w.reshape(32,45)
sums=F@As.T
projection=np.linalg.solve(Ct,Cts)
dual=np.linalg.solve(Ct,At.T)
D=dual@np.linalg.inv(At@dual)
T=projection+D@(As-At@projection)
target=F@T.T
base=sums@D.T
detail=target-base
srcpow=np.einsum("oi,ij,oj->o",F,Cs,F)
basepow=np.einsum("oi,ij,oj->o",base,Ct,base)
detailpow=np.einsum("oi,ij,oj->o",detail,Ct,detail)
gains=np.sqrt(np.maximum(srcpow-basepow,0)/np.maximum(detailpow,1e-20))
normalized=base+gains[:,None]*detail
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("RGB covariance metric:\n",Ql+Qc)
print("Projection of upper-left outer coefficient, luminance spatial map:")
# Retrieve the projection map in the orthonormal colour coordinates.
Tmode=np.kron(basis,np.eye(9))@T@np.kron(basis.T,np.eye(15))
print(Tmode[:9,0].reshape(3,3))
print("Projection of middle-left outer coefficient, luminance spatial map:")
print(Tmode[:9,5].reshape(3,3))
print("source power:",srcpow)
print("minimum power at preserved DC:",basepow)
print("norm-restoration gains:",gains)
for name,Z in [("projection",target),("norm_restored",normalized)]:
    tp=np.einsum("oi,ij,oj->o",Z,Ct,Z)
    cross=np.einsum("oi,ij,oj->o",Z,Cts,F)
    error=srcpow+tp-2*cross
    print(name)
    print(" relative metric error:",error/srcpow)
    print(" power ratio:",tp/srcpow)
    print(" cosine:",cross/np.sqrt(srcpow*tp))
    print(" DC error:",np.max(np.abs(Z@At.T-sums)))
    np.savez("/work/"+name+".npz",conv1_w=Z.reshape(32,3,3,3),conv1_b=b.copy())
np.savez("/work/projection_geometry.npz",Cs=Cs,Cint=Cint,Ct=Ct,Cts=Cts,T=T,D=D,idx=idx,
         source_power=srcpow,base=base,detail=detail,gains=gains,basis=basis,Kl=Kl,Kc=Kc,Ql=Ql,Qc=Qc)
