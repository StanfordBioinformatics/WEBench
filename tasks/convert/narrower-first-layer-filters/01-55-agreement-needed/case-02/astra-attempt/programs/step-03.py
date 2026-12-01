# WHY: Compute analytic smoothness-weighted kernel projections and their weight-norm diagnostics.
# No images, activations, or network outputs are computed.
import numpy as np
W = np.load("/work/source_weights.npz")
w = W["conv1_w"].reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep = np.flatnonzero(np.abs(coords[:,1]) <= 1)
N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
r2 = fx*fx+fy*fy
R = np.full((3,3),0.9) + 0.1*np.eye(3)
def energy(a,C):
    return np.einsum("oci,cd,ij,odj->o",a,R,C,a)
for alpha, blur in [(2.0,0.0),(2.0,0.35),(2.2,0.35),(2.4,0.35)]:
    spectrum = (r2+(2*np.pi/128)**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cov = np.fft.ifft2(spectrum).real
    cov /= cov[0,0]
    delta = coords[:,None,:]-coords[None,:,:]
    C = cov[delta[:,:,0] % N,delta[:,:,1] % N]
    Ct = C[np.ix_(keep,keep)]
    cross = C[:,keep]
    P = np.linalg.solve(Ct,cross.T).T
    m = np.linalg.solve(Ct,np.ones(9))
    m /= m.sum()
    t = w @ P
    dc = w.sum(axis=2)
    t += (dc-t.sum(axis=2))[:,:,None]*m
    d = dc[:,:,None]*m
    r = t-d
    qs, qt, qdc, qr = energy(w,C),energy(t,Ct),energy(d,Ct),energy(r,Ct)
    scale = np.sqrt(np.maximum(qs-qdc,qr)/np.maximum(qr,1e-15))
    embedded = np.zeros_like(w)
    embedded[:,:,keep] = t
    residual = energy(w-embedded,C)
    print("\nalpha, blur:",alpha,blur)
    print("covariance at distances 1,2,3:",np.round(cov[0,1:4],4))
    print("Relative kernel errors, per filter:",np.round(np.sqrt(residual/qs),3))
    print("DC-preserving energy-restoration gains:",np.round(scale,3))
    print("Source weighted norms:",np.round(np.sqrt(qs),3))
    print("Projection of left outer middle-row tap onto target support:")
    print(np.round(P[5].reshape(3,3),3))
    if alpha==2.2 and blur==0.35:
        np.savez("/work/projection_analysis.npz", C=C, Ct=Ct, P=P, m=m,
                 projected=t, dc_component=d, residual_component=r,
                 scale=scale, source_energy=qs, projected_energy=qt, R=R)
