# WHY: Check weight-norm balance under several analytic spectral metrics and account for padding masks; no images or network outputs are used.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
n=256
f=2*np.pi*np.fft.fftfreq(n)
lap=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
delta=pos[:,None,:]-pos[None,:,:]
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+pos[None,:,:]>=0)&
             (centres[:,None,:]+pos[None,:,:]<64),axis=2).astype(float)
mask=valid.T@valid/len(centres)

def metric(alpha,sigma,mass):
    spectrum=(lap+mass**2)**(-alpha)*np.exp(-sigma*sigma*lap)
    r=np.fft.ifft2(spectrum).real
    return r[delta[:,:,0]%n,delta[:,:,1]%n]/r[0,0]
def energy(C,rho):
    color=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    return np.einsum("oci,cd,ij,odj->o",w,color,C,w)

results=[]
for alpha in [1.0,1.2,1.4,1.5,1.6,1.8]:
    for sigma in [0.0,0.4,0.7]:
        for mass in [1/64,1/32,1/16,1/8]:
            C=metric(alpha,sigma,mass)
            for rho in [.85,.90,.95,.975]:
                e=energy(C*mask,rho)
                # Dispersion of metric kernel norms only, not any measured activation statistic.
                lognorm=.5*np.log(e)
                results.append((lognorm.std(),alpha,sigma,mass,rho,
                                np.exp(lognorm.mean()),C[7,8]))
print("Lowest weight-norm dispersion models:")
print("[log-norm std, spectral power, blur, mass, colour correlation, geometric mean norm, adjacent spatial correlation]")
for row in sorted(results)[:20]:
    print(tuple(round(float(x),5) for x in row))
print("\nReference fixed metrics, with and without padding:")
for alpha in [1.2,1.4,1.5,1.6]:
    C=metric(alpha,.4,1/16)
    for padded in [False,True]:
        e=energy(C*mask if padded else C,.9)
        print(alpha, "padding",padded,"lognorm std",np.std(.5*np.log(e)),
              "norm range",np.sqrt(e).min(),np.sqrt(e).max())
print("\nGeometry mask diagonal:",np.diag(mask))
np.savez("/work/kernel_geometry.npz",pos=pos,padding_mask=mask)
