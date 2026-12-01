# WHY: Compute analytic spectral metrics and kernel projection matrices.
# These calculations operate only on filter coefficients and fixed geometry.
import numpy as np

w = np.asarray(W["conv1_w"],dtype=np.float64)
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
q /= np.linalg.norm(q,axis=1,keepdims=True)
v = np.einsum("ac,ocuv->oauv", q,w).reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
ix = np.flatnonzero(np.abs(coords[:,1])<=1)
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
r2 = freq[:,None]**2 + freq[None,:]**2

def metric(alpha,sigma):
    spectrum = (r2 + (2*np.pi/64)**2)**(-alpha/2)*np.exp(-sigma*sigma*r2)
    corr = np.fft.ifft2(spectrum).real
    corr /= corr[0,0]
    delta = coords[:,None,:] - coords[None,:,:]
    return corr[delta[:,:,0] % N,delta[:,:,1] % N]

def projection(C):
    A = C[np.ix_(ix,ix)]
    cross = C[np.ix_(ix,np.arange(15))]
    T = np.linalg.solve(A,cross)
    z = np.linalg.solve(A,np.ones(9))
    z /= z.sum()
    T += z[:,None]*(1-T.sum(axis=0))[None,:]
    return T

for alpha,sigma in [(2.,0.),(2.,.35),(2.,.5),(2.2,.45),(2.5,.55)]:
    C = metric(alpha,sigma)
    T = projection(C)
    vp = np.einsum("ij,ocj->oci",T,v)
    e = np.einsum("oci,ij,ocj->oc",v,C,v)
    ep = np.einsum("oci,ij,ocj->oc",vp,C[np.ix_(ix,ix)],vp)
    embed = np.zeros_like(v)
    embed[:,:,ix] = vp
    err = embed-v
    ee = np.einsum("oci,ij,ocj->oc",err,C,err)
    print("\nalpha, sigma",alpha,sigma)
    print("lag-one correlation",C[7,6])
    print("projection of middle-left outer coefficient:\n",np.round(T[:,5].reshape(3,3),4))
    print("projection of upper-left outer coefficient:\n",np.round(T[:,0].reshape(3,3),4))
    print("relative squared errors by colour mode",np.round(ee.sum(axis=0)/e.sum(axis=0),4))
    print("luminance retained energies",np.round(ep[:,0]/e[:,0],3))
    print("maximum DC error",np.max(np.abs(vp.sum(axis=2)-v.sum(axis=2))))
