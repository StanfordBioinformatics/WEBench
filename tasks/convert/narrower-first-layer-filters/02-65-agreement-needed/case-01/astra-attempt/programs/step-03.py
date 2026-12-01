# WHY: Compare weight-space projection errors under fixed natural-image spectral priors.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
down=np.sum(D["conv2_w"]**2,axis=(0,2,3))
coords=np.array([(r,c) for r in range(-1,2) for c in range(-2,3)])
ix=np.array([i for i,(r,c) in enumerate(coords) if abs(c)<=1])
N=256
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy
lum=w.sum(axis=1).reshape(32,15)/np.sqrt(3)
chrom=(w-w.mean(axis=1,keepdims=True)).reshape(32,3,15)
for alpha in [2.0,2.5,3.0,3.5]:
  for blur in [0.,0.4]:
    spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cov=np.fft.ifft2(spec).real
    cov/=cov[0,0]
    delta=coords[:,None,:]-coords[None,:,:]
    K=cov[delta[:,:,0]%N,delta[:,:,1]%N]
    Ktt=K[np.ix_(ix,ix)]
    Kts=K[ix,:]
    # Constrained spectral projection: retain each colour's exact DC gain.
    P=np.linalg.solve(Ktt,Kts)
    u=np.linalg.solve(Ktt,np.ones(9))
    P+=u[:,None]*(1-P.sum(axis=0))[None,:]/u.sum()
    wp=np.einsum("ts,ocs->oct",P,w.reshape(32,3,15))
    l=wp.sum(axis=1)/np.sqrt(3)
    c=wp-wp.mean(axis=1,keepdims=True)
    L=np.einsum("oi,ij,oj->o",lum,K,lum)
    C=np.einsum("oci,ij,ocj->o",chrom,K,chrom)
    Lt=np.einsum("oi,ij,oj->o",l,Ktt,l)
    Ct=np.einsum("oci,ij,ocj->o",c,Ktt,c)
    # Shared RGB component + modest colour-opponent components.
    E=2.9*L+0.05*C
    Et=2.9*Lt+0.05*Ct
    error=w.reshape(32,3,15).copy()
    error[:,:,ix]-=wp
    el=error.sum(axis=1)/np.sqrt(3)
    ec=error-error.mean(axis=1,keepdims=True)
    R=2.9*np.einsum("oi,ij,oj->o",el,K,el)+0.05*np.einsum("oci,ij,ocj->o",ec,K,ec)
    norm_scatter=np.std(np.log(E/down))
    print("alpha,blur",alpha,blur,
          "energy/down log scatter",round(norm_scatter,3),
          "weighted relative squared error",round(np.sum(down*R)/np.sum(down*E),3),
          "energy retained range",np.round([np.min(Et/E),np.median(Et/E),np.max(Et/E)],3))
    if alpha==2.5 and blur==0.4:
      print("predict left-middle omitted pixel:\n",np.round(P[:,5].reshape(3,3),3))
      print("per-filter retained energy:",np.round(Et/E,3))
