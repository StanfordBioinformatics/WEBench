# WHY: Weight-only least squares and Fourier operator analysis; no inputs, network outputs, or activations are computed.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; d=w.sum((2,3))
for name,extra in [("constant",np.ones((32,1))),
                   ("constant-and-norm",np.c_[np.ones(32),np.linalg.norm(w.reshape(32,-1),axis=1)])]:
    X=np.c_[-d,extra]
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    resid=b-X@coef
    print(name,"standardised colour centre",coef[:3],"pixel centre",.5+.25*coef[:3],
          "nuisance",coef[3:],"residual RMS",np.sqrt(np.mean(resid**2)))
# Fourier-space inversion restricted to the existing first-layer support.
n=192
f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
offsets=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
E=np.exp(1j*(fy.reshape(-1,1)*offsets[:,0]+fx.reshape(-1,1)*offsets[:,1]))
bt=np.arange(-5,6)
B1=np.cos(f[:,None]*bt)@z["cam_blur"]
B=(B1[:,None]*B1[None,:]).reshape(-1)
target=w.reshape(96,15).T
for power in (1.,1.25,1.5):
    P=(.04+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-power)
    p=P.reshape(-1); p/=p.sum()
    A=E*B[:,None]
    H=np.real(A.conj().T@(p[:,None]*A))
    K=np.real(A.conj().T@(p[:,None]*E))
    G=np.real(E.conj().T@(p[:,None]*E))
    raw=np.linalg.solve(H,K)
    # Preserve each filter's exact DC gain.
    one=np.ones(15)
    v=np.linalg.solve(H,one); v/=one@v
    T=raw+v[:,None]*(one-one@raw)[None,:]
    adapted=T@target
    orig_energy=np.sum(target*(G@target))
    effective_energy=np.sum(adapted*(H@adapted))
    error=np.sum(target*(G@target))-2*np.sum(adapted*(K@target))+effective_energy
    print("power",power,"operator condition",np.linalg.cond(H),
          "coefficient gain",np.linalg.norm(adapted)/np.linalg.norm(target),
          "relative weighted error",error/orig_energy,
          "energy ratio",effective_energy/orig_energy)
