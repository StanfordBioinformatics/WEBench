# WHY: Analyze analytic kernel metrics and spatial projection coefficients.
# No images, network outputs, or activations are computed.
import numpy as np
from scipy.fft import ifft2
z=np.load("/work/source_weights.npz")
w=z["conv1_w"].reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel=np.flatnonzero(np.abs(xy[:,1])<=1)
dy=xy[:,None,0]-xy[None,:,0]
dx=xy[:,None,1]-xy[None,:,1]
N=512
f=np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
sinc=np.sinc(f[:,None])*np.sinc(f[None,:])
lum=w.sum(axis=1)/np.sqrt(3)
chrw=w-lum[:,None,:]/np.sqrt(3)
outnorm=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
specs=[(2.2,0),(2.6,0),(2.8,0),(3.0,0),(3.2,0),
       (2.0,4),(2.2,2),(2.2,4),(2.2,6),(2.4,4)]
for alpha,aa in specs:
    power=(r2+(1/64)**2)**(-alpha/2)*sinc**aa
    cov=ifft2(power).real
    cov/=cov[0,0]
    C=cov[dy%N,dx%N]
    el=np.einsum("oi,ij,oj->o",lum,C,lum)
    ec=np.einsum("oci,ij,ocj->o",chrw,C,chrw)
    norm=np.sqrt(2.8*el+.1*ec)
    Q=C[np.ix_(sel,sel)]
    P=np.linalg.solve(Q,C[sel,:])
    # Enforce each spatial filter's sum exactly.
    q1=np.linalg.solve(Q,np.ones(9))
    P+=np.outer(q1/q1.sum(), np.ones(15)-P.sum(axis=0))
    compressed=np.einsum("ij,ocj->oci",P,w)
    lc=compressed.sum(axis=1)/np.sqrt(3)
    cc=compressed-lc[:,None,:]/np.sqrt(3)
    eproj=2.8*np.einsum("oi,ij,oj->o",lc,Q,lc)+.1*np.einsum("oci,ij,ocj->o",cc,Q,cc)
    cross=2.8*np.einsum("oi,ij,oj->o",lc,C[sel,:],lum)+.1*np.einsum("oci,ij,ocj->o",cc,C[sel,:],chrw)
    cosine=cross/np.sqrt(eproj*norm**2)
    print(f"alpha={alpha:.1f} lowpass={aa}: r1={cov[0,1]:.3f}, r2={cov[0,2]:.3f}, "
          f"lognorm spread={np.std(np.log(norm)):.3f}, "
          f"spread relative to conv2 norms={np.std(np.log(norm/outnorm)):.3f}, "
          f"median projection cosine={np.median(cosine):.3f}, min={cosine.min():.3f}")
    if (alpha,aa) in [(2.8,0),(2.2,4),(3.0,0)]:
        print("  Norms:",np.round(norm,3))
        print("  Weights distributing the middle-row left outer coefficient:")
        print(np.round(P[:,5].reshape(3,3),3))
        print("  Projected/source norm ratios:",np.round(np.sqrt(eproj)/norm,3))
