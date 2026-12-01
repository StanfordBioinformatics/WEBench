# WHY: Analyze kernel-only spectral projections under stated smoothness priors.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]], dtype=float)
q /= np.linalg.norm(q, axis=1, keepdims=True)
wc = np.einsum("ac,ochw->oahw", q, w).reshape(32,3,15)
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.flatnonzero(np.abs(pos[:,1]) <= 1)
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
r2 = f[:,None]**2 + f[None,:]**2
delta = pos[:,None,:] - pos[None,:,:]
def metric(power, blur):
    spectrum = (r2 + (2*np.pi/64)**2)**(-power/2) * np.exp(-blur**2*r2)
    ac = np.fft.ifft2(spectrum).real
    ac /= ac[0,0]
    return ac[delta[:,:,0] % N, delta[:,:,1] % N]
def project(C):
    Css = C[np.ix_(idx,idx)]
    M = np.linalg.solve(Css, C[idx])
    t = np.linalg.solve(Css, np.ones(9))
    t /= t.sum()
    M += t[:,None]*(1-M.sum(axis=0))[None,:]
    return M, t
for power,blur in [(2.0,0.0),(2.0,0.4),(2.3,0.35),(2.6,0.4),(2.8,0.5)]:
    C = metric(power,blur)
    M,t = project(C)
    projected = np.einsum("kj,oaj->oak",M,wc)
    E = wc.copy()
    E[:,:,idx] -= projected
    err = np.einsum("oaj,jk,oak->oa",E,C,E)
    energy = np.einsum("oaj,jk,oak->oa",wc,C,wc)
    ratios = np.sum(err,axis=0)/np.sum(energy,axis=0)
    print("\nPower, blur:",power,blur)
    print("C at displacement (1,0), (2,0):",C[7,8],C[7,9])
    print("Mapping of middle-row left outer coefficient to 3x3:")
    print(np.round(M[:,5].reshape(3,3),4))
    print("Mapping of upper-left outer coefficient:")
    print(np.round(M[:,0].reshape(3,3),4))
    print("Relative spectral errors by colour:",np.round(ratios,4))
    print("Luminance kernel energies:",np.round(energy[:,0],3))
