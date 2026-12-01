# WHY: Compute DC-constrained kernel projections and analytic norm-restoration factors.
# These are weight-space calculations, not activation measurements.
import numpy as np
s=np.load("/work/source_weights.npz")
m=np.load("/work/geometry_metrics.npz")
u=m["u"]
xy=m["xy"]
keep=m["keep"]
G=m["G"]
params=m["params_7"]
alpha,blur=params[:2]
amps=params[2:]
N=512
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
spec[0,0]=0
cov=np.fft.ifft2(spec).real
cov/=cov[0,0]
d=xy[:,None,:]-xy[None,:,:]
C=cov[d[:,:,0]%N,d[:,:,1]%N]
Q=np.zeros((45,45))
Qi=np.zeros_like(Q)
for c in range(3):
    block=amps[c]+amps[c+3]*C
    Qi[c*15:(c+1)*15,c*15:(c+1)*15]=block
    Q[c*15:(c+1)*15,c*15:(c+1)*15]=block*G
kk=np.concatenate([keep+c*15 for c in range(3)])
H=Q[np.ix_(kk,kk)]
Hi=Qi[np.ix_(kk,kk)]
R=Q[kk,:]
A=np.kron(np.eye(3),np.ones((1,9)))
B=np.kron(np.eye(3),np.ones((1,15)))
ha=np.linalg.solve(H,A.T)
fix=ha@np.linalg.inv(A@ha)
T=np.linalg.solve(H,R)
T+=fix@(B-A@T)
vf=np.einsum("kc,ocij->okij",u,s["conv1_w"]).reshape(32,45)
p=vf@T.T
print("metric parameters:",params)
print("maximum color-sum error:",np.max(np.abs(p@A.T-vf@B.T)))
for name,M,MS in [("interior",Hi,Qi),("padding_averaged",H,Q)]:
    ma=np.linalg.solve(M,A.T)
    base=(ma@np.linalg.inv(A@ma)@(vf@B.T).T).T
    source=np.einsum("oi,ij,oj->o",vf,MS,vf)
    projected=np.einsum("oi,ij,oj->o",p,M,p)
    base_energy=np.einsum("oi,ij,oj->o",base,M,base)
    gains=np.sqrt(np.maximum(source-base_energy,0)/
                  np.maximum(projected-base_energy,1e-12))
    print(name, "norm gain:",np.round(gains,4))
    print(name, "source-minus-minimum-DC energy:",np.round(source-base_energy,4))
    corrected=base+gains[:,None]*(p-base)
    print(name, "corrected norm ratios:",
          np.round(np.sqrt(np.einsum("oi,ij,oj->o",corrected,M,corrected)/source),6))
    np.savez("/work/projection_"+name+".npz",
             projected=p,base=base,gains=gains,corrected=corrected,
             Q=Q,Qi=Qi,H=H,Hi=Hi,R=R,u=u,
             original=vf,params=params)
