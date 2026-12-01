# WHY: Construct and inspect weight-only regularized convolution inverses.
# The metric is a prescribed Fourier-weighted kernel norm, not network behavior.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_arrays.npz")
A = z["cam_gain"][0]*z["cam_mix"]
gamma = z["cam_gamma"]
blur = z["cam_blur"]
noisevar = z["cam_noise"][0]**2 + .5*z["cam_noise"][1]**2
C = .9*np.ones((3,3)) + .1*np.eye(3)
n=256
f=np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
b1=np.cos(2*np.pi*f[:,None]*np.arange(-5,6)[None,:])@blur
B=b1[:,None]*b1[None,:]
P=(fx*fx+fy*fy+(1/128)**2)**(-1.2)
P/=P.mean()
rxx=np.fft.ifft2(P).real
rbb=np.fft.ifft2(P*B*B).real
rbx=np.fft.ifft2(P*B).real
# The image standardization suggests reference RGB variance 1.
# Bounded symmetric moments of the mixed camera signal determine the
# coefficients of its response curve's constant and linear components.
s2 = np.diag(A@C@A.T)*rbb[0,0]/16 + noisevar
radius = .5*A.sum(axis=1)
beta_a = .5*(radius**2/s2-1)
mom = np.zeros((42,3)); mom[0]=1
for j in range(1,21):
    mom[2*j] = mom[2*j-2]*radius**2*(j-.5)/(beta_a+j-.5)
coef = np.ones(3)*.5
D=np.zeros(3); d=np.zeros(3)
for order in range(1,40):
    coef=coef*(gamma-(order-1))*2/order
    if order%2:
        D += coef*mom[order+1]/s2
    else:
        d += 4*coef*mom[order]
T=np.diag(D)@A
N=np.diag(16*D*D*noisevar)
coords=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
def patch(r):
    return r[delta[:,:,0]%n,delta[:,:,1]%n]
Gx=np.kron(C,patch(rxx))
Gy=np.kron(T@C@T.T,patch(rbb))+np.kron(N,np.eye(15))
Gyx=np.kron(T@C,patch(rbx))
K=z["conv1_w"].reshape(32,45)
rhs=Gyx@K.T
H0=solve(Gy,rhs,assume_a="pos")
# Exact DC constraints: each filter's three color coefficients are preserved.
E=np.kron(np.eye(3),np.ones((1,15)))
target=z["conv1_w"].sum(axis=(2,3))@np.linalg.inv(T)
GE=solve(Gy,E.T,assume_a="pos")
H=H0+GE@solve(E@GE,target.T-E@H0,assume_a="pos")
H=H.T
orig=np.einsum("oi,ij,oj->o",K,Gx,K)
out=np.einsum("oi,ij,oj->o",H,Gy,H)
cross=np.einsum("oi,ij,oj->o",H,Gyx,K)
err=out+orig-2*cross
print("Prior spatial correlations:", rxx[0,1],rxx[0,2])
print("Blurred spectral norm:", rbb[0,0])
print("Response slopes:",D,"offsets:",d)
print("Bounded-moment shape parameters:", beta_a)
print("Per-filter kernel metrics: row, relative residual, norm ratio, normalized inner product")
for i in range(32):
    print(i, round(np.sqrt(max(0,err[i])/orig[i]),3),
          round(np.sqrt(out[i]/orig[i]),3),
          round(cross[i]/np.sqrt(orig[i]*out[i]),3))
print("Kernel coefficient range:",H.min(),H.max())
print("Maximum DC error:",np.max(np.abs(H@E.T-target)))
np.savez("/work/operator_design.npz",H=H,T=T,D=D,d=d,P=P,B=B,C=C,N=N,
         K=K,Gx=Gx,Gy=Gy,Gyx=Gyx,orig=orig,out=out,cross=cross)
