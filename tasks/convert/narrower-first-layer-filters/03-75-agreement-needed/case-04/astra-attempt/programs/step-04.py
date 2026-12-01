# WHY: Derive DC-constrained kernel projections and analytic energy corrections, entirely from weights and a fixed spatial metric.
import numpy as np
W=np.load("/work/source_weights.npz")
w=W["conv1_w"]
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inner=np.array([i for i,(y,x) in enumerate(coords) if abs(x)<=1])
d=coords[:,None,:]-coords[None,:,:]

def projection(alpha,rho):
    spec=(fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
    C=np.fft.ifft2(spec).real
    C/=C[0,0]
    S=C[d[:,:,0]%N,d[:,:,1]%N]
    T=S[np.ix_(inner,inner)]
    cross=S[np.ix_(inner,np.arange(15))]
    q=np.linalg.solve(T,np.ones(9))
    q/=q.sum()
    M=np.linalg.solve(T,cross)
    M+=q[:,None]*(1-M.sum(axis=0))[None,:]
    p=np.einsum("ji,oci->ocj",M,w.reshape(32,3,15))
    R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    def energy(k,A):
        return np.einsum("oci,cd,ij,odj->o",k,R,A,k)
    source_energy=energy(w.reshape(32,3,15),S)
    projected_energy=energy(p,T)
    dc=w.sum(axis=(2,3))
    carrier=dc[:,:,None]*q[None,None,:]
    base_energy=energy(carrier,T)
    gain=np.sqrt(np.maximum(source_energy-base_energy,0)/np.maximum(projected_energy-base_energy,1e-15))
    normalized=carrier+(p-carrier)*gain[:,None,None]
    cross_energy=np.einsum("oci,cd,ij,odj->o",p,R,S[np.ix_(inner,np.arange(15))],w.reshape(32,3,15))
    correlation=cross_energy/np.sqrt(source_energy*projected_energy)
    return S,M,p,normalized,gain,correlation,source_energy

for alpha in (2.2,2.8,3.1,3.3,3.5):
    S,M,p,pn,gain,corr,energy=projection(alpha,.95)
    print("alpha",alpha)
    print("outer-left, centre-row projection:\n",np.round(M[:,5].reshape(3,3),4))
    print("per-filter correlations:",np.round(corr,3))
    print("contrast gains:",np.round(gain,3))
    print("mean correlation",round(float(corr.mean()),4),
          "DC maximum error",np.max(abs(pn.sum(axis=2)-w.sum(axis=(2,3)))),
          "weight range",pn.min(),pn.max())
np.savez("/work/projection_diagnostics.npz",
         **{str(a):projection(a,.95)[1] for a in (2.2,2.8,3.1,3.3,3.5)})
