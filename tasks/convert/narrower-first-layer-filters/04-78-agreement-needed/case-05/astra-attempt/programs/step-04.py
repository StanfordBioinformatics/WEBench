# WHY: Assess sensitivity of weight-derived energies to analytic spectral priors, without evaluating network behavior.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dif=pos[:,None,:]-pos[None,:,:]
N=256; f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij")
color=np.array([2.75,.20,.05])
print("Columns: alpha; square roots of source kernel spectral energies")
for alpha in [1.8,2.0,2.2,2.4,2.6,2.8,3.0,3.2]:
    Cs=[]
    for c in range(3):
        p=alpha if c==0 else alpha+0.6
        S=(fx*fx+fy*fy+(1/64)**2)**(-p/2)*(np.sinc(fx)*np.sinc(fy))**2
        cov=np.fft.ifft2(S).real; cov/=cov[0,0]
        Cs.append(cov[dif[:,:,0]%N,dif[:,:,1]%N])
    V=np.einsum("oci,cij,ocj,c->o",a,np.array(Cs),a,color)
    print(alpha,np.round(np.sqrt(V),3))
    print("  log-energy dispersion:",float(np.std(np.log(V))))
print("Conv2 output DC-by-input matrix singular values:")
M=D["conv2_w"].sum(axis=(2,3))
print(np.round(np.linalg.svd(M,compute_uv=False),4))
print("Conv2 fraction of energy in its constant spatial component:",
      float(np.sum(M*M)/15/np.sum(D["conv2_w"]**2)))
