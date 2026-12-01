# WHY: Compute weight-only covariance norms under explicit analytic spatial/colour priors, plus conv2 weight autocorrelations.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
v = z["conv2_w"]
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
n = 256
freq = 2*np.pi*np.fft.fftfreq(n)
fy, fx = np.meshgrid(freq, freq, indexing="ij")
r2 = fx*fx + fy*fy
def spatial_cov(alpha, blur):
    spec = (r2+(2*np.pi/64)**2)**(-alpha/2) * np.exp(-blur**2*r2)
    ac = np.fft.ifft2(spec).real
    ac /= ac[0,0]
    dif = coords[:,None,:]-coords[None,:,:]
    return ac[dif[:,:,0]%n,dif[:,:,1]%n], ac
cc = 0.85*np.ones((3,3)) + 0.15*np.eye(3)
importance = np.linalg.norm(v,axis=(0,2,3)) if False else np.sqrt((v*v).sum((0,2,3)))
print("Quadratic kernel energies by smoothness prior; colour correlation fixed to 0.85")
for alpha, blur in [(2,0),(2,0.4),(2,0.6),(2.5,0),(2.5,0.4),(3,0)]:
    cs, ac = spatial_cov(alpha,blur)
    e = np.einsum("ocs,cd,st,odt->o",w,cc,cs,w)
    print("alpha,blur", alpha,blur, "C(1),C(2)", np.round(ac[0,1:3],4),
          "energy",np.round(e,3))
    print("log-energy std", np.std(np.log(e)), "corr with conv2 column energy",
          np.corrcoef(np.log(e),np.log(importance**2))[0,1])
print("conv2 spatial correlations:")
for axis in [2,3]:
    for d in range(1,v.shape[axis]):
        a=[slice(None)]*4; b=[slice(None)]*4
        a[axis]=slice(None,-d); b[axis]=slice(d,None)
        va,vb=v[tuple(a)],v[tuple(b)]
        print(axis,d,np.sum(va*vb)/np.sqrt(np.sum(va*va)*np.sum(vb*vb)))
print("conv2 input-channel Gram diagonal/offdiagonal norm ratio:")
g = np.einsum("ocij,odij->cd",v,v)
print(np.linalg.norm(g-np.diag(np.diag(g)))/np.linalg.norm(np.diag(np.diag(g))))
