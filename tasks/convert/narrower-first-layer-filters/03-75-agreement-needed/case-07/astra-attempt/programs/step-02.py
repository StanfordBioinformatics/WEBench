# WHY: Analyze filter energies under stated analytic spatial/colour metrics.
# This transforms weights only; it does not run a network or generate image activations.
import numpy as np
from scipy.optimize import least_squares
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
n2 = np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3)))
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = coords[:,None,0]-coords[None,:,0]
dx = coords[:,None,1]-coords[None,:,1]
N=256
f=2*np.pi*np.fft.fftfreq(N)
ky,kx=np.meshgrid(f,f,indexing="ij")
lap=4*np.sin(ky/2)**2+4*np.sin(kx/2)**2
rad2=ky*ky+kx*kx
def spatial(alpha,blur,k0=.10):
    ps=(k0*k0+lap)**(-alpha/2)*np.exp(-blur*blur*rad2)
    cov=np.fft.ifft2(ps).real
    cov/=cov[0,0]
    return cov[dy%N,dx%N], cov
luma=w.sum(axis=1)/np.sqrt(3)
chroma=w-w.mean(axis=1,keepdims=True)
L=luma.reshape(32,15)
C=chroma.reshape(32,3,15)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for alpha,blur in [(2.,0.),(2.,.4),(2.4,.4),(2.8,.4),(3.,.6)]:
    Kl,cl=spatial(alpha,blur)
    Kc,cc=spatial(alpha+.4,blur+.15)
    vl=np.einsum("oi,ij,oj->o",L,Kl,L)
    vc=np.einsum("oci,ij,ocj->o",C,Kc,C)
    variance=2.8*vl+.1*vc
    print("prior",alpha,blur,"luma corr at x=1,2,4:",cl[0,[1,2,4]])
    print("std:",np.sqrt(variance))
    print("log-std spread:", np.std(.5*np.log(variance)),
          "relative to conv2 norms:",np.std(.5*np.log(variance)-np.log(n2)))
print("luma DC:",w.sum(axis=(1,2,3)))
print("chroma DC energy:",np.sum(chroma.sum(axis=(2,3))**2,axis=1))
np.savez("/work/weight_analysis.npz", coords=coords, incoming_norm=n2)
