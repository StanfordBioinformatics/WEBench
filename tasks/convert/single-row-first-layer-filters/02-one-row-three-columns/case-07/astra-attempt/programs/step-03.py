# WHY: Derive a spectral kernel metric from weight norms; no images, activations, or logits are computed.
import numpy as np
from scipy.optimize import minimize, nnls
z = np.load("/work/source_weights.npz")
w,b = z["conv1_w"], z["conv1_b"]
C = np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
C /= np.linalg.norm(C,axis=1,keepdims=True)
wc = np.einsum("ac,ocuv->oauv", C,w)
N=96
f = 2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
q0=2*np.pi/64
energy=np.abs(np.fft.fft2(wc,s=(N,N),axes=(-2,-1)))**2

def basis(beta):
    S=(r2+q0*q0)**(-beta/2)*np.exp(-0.12*r2)
    S/=S.mean()
    return S

def energies(bl,bc):
    sl,sc=basis(bl),basis(bc)
    return np.stack([(energy[:,0]*sl).mean(axis=(1,2)),
                     (energy[:,1]*sc).mean(axis=(1,2)),
                     (energy[:,2]*sc).mean(axis=(1,2))],axis=1)

print("Equal-norm metric fits (unit target squared filter norm):")
for bl in [1.8,2.2,2.6,3.0]:
    for bc in [2.6,3.2,3.8]:
        E=energies(bl,bc)
        a,err=nnls(E,np.ones(32))
        norms=E@a
        print("beta",bl,bc,"color scales",np.round(a,4),
              "relative rms",round(err/np.sqrt(32),4),
              "norm range",np.round([norms.min(),norms.max()],3))

def obj(p):
    E=energies(p[0],p[1])
    a=np.array([1,np.exp(p[2]),np.exp(p[3])])
    logs=np.log(E@a)
    return np.mean((logs-logs.mean())**2)
opt=minimize(obj,[2.4,3.3,np.log(.10),np.log(.025)],
             bounds=[(1.5,3.5),(2.0,4.5),(-6,0),(-8,-1)],
             method="L-BFGS-B")
p=opt.x
E=energies(p[0],p[1])
a=np.array([1,np.exp(p[2]),np.exp(p[3])])
a/=np.exp(np.mean(np.log(E@a)))
print("Best log-norm fit:",p,"color scales",a,"log rms",np.sqrt(opt.fun))
print("Per-filter squared metric norms:",np.round(E@a,3))
print("Pixel-space covariance under this weight metric:\n",C.T@np.diag(a)@C)
print("Spatial metric correlations luminance:",np.fft.ifft2(basis(p[0])).real[0,:5])
print("Spatial metric correlations chrominance:",np.fft.ifft2(basis(p[1])).real[0,:5])

# This is a regression between supplied biases and supplied DC kernel coefficients.
# It is not a regression onto examples or network behavior.
dc=w.sum(axis=(2,3))
A=np.column_stack([-dc,np.ones(32)])
coef=np.linalg.lstsq(A,b,rcond=None)[0]
print("Bias/DC weight relation: inferred RGB offset, shared residual",coef)
print("Bias fit residual rms:",np.sqrt(np.mean((A@coef-b)**2)))
np.savez("/work/metric_analysis.npz",color_basis=C, beta=p[:2], color_scale=a,
         offset=coef[:3], beta_residual=coef[3])
