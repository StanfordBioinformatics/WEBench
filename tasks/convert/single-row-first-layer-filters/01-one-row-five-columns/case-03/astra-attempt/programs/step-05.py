# WHY: Construct a DC-preserving row projection and examine a weight-norm correction based only on the vertically even source kernels.
import numpy as np
D=np.load("/work/source_weights.npz")
params=np.load("/work/norm_metric_inference.npz")["free"]
alpha,rho,beta=params
w=D["conv1_w"]
wf=w.reshape(32,3,15)
even=(w+w[:,:,::-1,:])/2
odd=w-even
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
N=256
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
ac=np.fft.ifft2((fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)).real
ac/=ac[0,0]
C=ac[delta[:,:,0]%N,delta[:,:,1]%N]
ix=np.arange(5,10)
Cr=C[np.ix_(ix,ix)]
Cc=rho*np.ones((3,3))+(1-rho)*np.eye(3)
one=np.ones(5)
KKT=np.block([[Cr,one[:,None]],[one[None,:],np.zeros((1,1))]])
P=np.linalg.solve(KKT,np.vstack([C[ix,:],np.ones((1,15))]))[:5]
p=np.einsum("ij,ocj->oci",P,wf)
s=w.sum(axis=2)
def norm2(v,M):
    return np.einsum("oci,cd,ij,odj->o",v,Cc,M,v)
qfull=norm2(wf,C)
qeven=norm2(even.reshape(32,3,15),C)
qodd=norm2(odd.reshape(32,3,15),C)
qproj=norm2(p,Cr)
qsum=norm2(s,Cr)
v=np.linalg.solve(Cr,one)
v/=v.sum()
base=wf.sum(axis=2)[:,:,None]*v
d=p-base
qbase=norm2(base,Cr)
qd=norm2(d,Cr)
scale=np.sqrt(np.maximum(qeven-qbase,0)/np.maximum(qd,1e-20))
corrected=base+scale[:,None,None]*d
print("Inferred alpha, colour rho, norm-balance exponent:",params)
print("Minimum-norm DC carrier:",np.round(v,5))
print("filter | odd energy fraction | sum/even norm | proj/even norm | DC residual scale")
for o in range(32):
    print(f"{o:2d} {qodd[o]/qfull[o]:7.3f} {np.sqrt(qsum[o]/qeven[o]):7.3f}",
          f"{np.sqrt(qproj[o]/qeven[o]):7.3f} {scale[o]:7.3f}")
print("Infeasible even-norm targets:",np.where(qeven < qbase)[0])
print("Even-norm correction DC max error:",np.max(np.abs(corrected.sum(axis=2)-wf.sum(axis=2))))
print("Target norm relative error:",np.max(np.abs(norm2(corrected,Cr)/qeven-1)))
print("Euclidean relative change from row sum:",np.linalg.norm(corrected-s)/np.linalg.norm(s))
print("Max coefficient:",np.max(np.abs(corrected)))
np.savez("/work/row_projection_design.npz",alpha=alpha,rho=rho,beta=beta,
         C=C,Cr=Cr,Cc=Cc,P=P,projection=p,row_sum=s,corrected=corrected,
         scale=scale,qfull=qfull,qeven=qeven,qodd=qodd,qbase=qbase)
