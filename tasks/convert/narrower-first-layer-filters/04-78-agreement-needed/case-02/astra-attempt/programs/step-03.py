# WHY: Construct and inspect analytic kernel-space projections, without images or network execution.
import numpy as np

d = np.load("/work/source_weights.npz")
w = d["conv1_w"]
src = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
tidx = np.array([i for i,(y,x) in enumerate(src) if abs(x)<=1])
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
r2 = f[:,None]**2 + f[None,:]**2
delta = src[:,None,:] - src[None,:,:]
rgb = np.array([[1.0,.95,.90],[.95,1.0,.94],[.90,.94,1.0]])

def metric(alpha, blur):
    spectrum = (r2+(2*np.pi/64)**2)**(-alpha) * np.exp(-blur**2*r2)
    kernel = np.fft.ifft2(spectrum).real
    kernel /= kernel[0,0]
    return kernel[delta[:,:,0] % N, delta[:,:,1] % N]

def project(C):
    A = C[np.ix_(tidx,tidx)]
    P = np.linalg.solve(A, C[tidx,:])
    q = np.linalg.solve(A, np.ones(9))
    q /= q.sum()
    P += q[:,None] * (1-P.sum(axis=0))[None,:]
    return P, q, A

def norms(v,C):
    return np.einsum("oci,cd,odj,ij->o",v,rgb,v,C)

for alpha,blur in [(1.0,.3),(1.0,.5),(1.0,.7),(1.2,.4),(1.2,.6)]:
    C=metric(alpha,blur)
    P,q,A=project(C)
    v=w.reshape(32,3,15)
    u=v@P.T
    vs=norms(v,C)
    vt=norms(u,A)
    cross=np.einsum("oci,cd,odj,ij->o",v,rgb,u,C[:,tidx])
    err=vs+vt-2*cross
    dc=v.sum(axis=2)
    base=dc[:,:,None]*q
    vd=norms(base,A)
    vac=norms(u-base,A)
    gain=np.sqrt(np.maximum(vs-vd,0)/np.maximum(vac,1e-20))
    print("\nalpha, blur:",alpha,blur)
    print("C at distances 1,2:",C[7,8],C[7,9])
    print("Outer middle-row projection:\n",np.round(P[:,5].reshape(3,3),4))
    print("Outer top-row projection:\n",np.round(P[:,0].reshape(3,3),4))
    print("Energy retained vt/vs:",np.round(vt/vs,3))
    print("Relative weighted error:",np.round(err/vs,3))
    print("DC-preserving equal-norm gains:",np.round(gain,3))
    print("Weighted total relative error:",err.sum()/vs.sum())
