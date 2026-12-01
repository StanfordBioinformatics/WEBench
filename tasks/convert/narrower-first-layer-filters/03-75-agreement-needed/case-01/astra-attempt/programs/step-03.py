# WHY: Compare weight-only normalization geometries; no images, activations, or logits are computed.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]; v=D["conv2_w"]
q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
q/=np.linalg.norm(q,axis=1,keepdims=True)
wf=np.einsum("ac,ocij->oaij",q,w).reshape(32,3,15)
m=np.sum(v*v,axis=(0,2,3))
vn=v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True))
mn=np.sum(vn*vn,axis=(0,2,3))
N=256
fy=np.fft.fftfreq(N)[:,None]; fx=np.fft.fftfreq(N)[None,:]
r2=fx*fx+fy*fy
pts=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=pts[:,None]-pts[None,:]
records=[]
for alpha in np.arange(1.8,3.61,.1):
    for blur in np.arange(0.,1.01,.1):
        spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi*np.pi*blur**2*r2)
        cov=np.fft.ifft2(spec).real
        cov/=cov[0,0]
        S=cov[delta[:,:,0]%N,delta[:,:,1]%N]
        es=np.einsum("ocp,pq,ocq->oc",wf,S,wf)
        for rho in np.arange(.70,.991,.01):
            e=es@np.array([1+2*rho,1-rho,1-rho])
            scores=[np.std(np.log(e)), np.std(np.log(e/m)), np.std(np.log(e/mn))]
            records.append([*scores,alpha,blur,rho,cov[0,1],cov[0,2]])
R=np.array(records)
for j,label in enumerate(["equal filter metric norms","raw conv2 column balance","row-normalized conv2 balance"]):
    ids=np.argsort(R[:,j])[:6]
    print(label)
    print("spread_equal, spread_raw, spread_rownorm, alpha, blur, rho, C1, C2")
    print(np.round(R[ids],4))
# Inspect several a priori useful, non-extreme metrics.
for alpha,blur,rho in [(2.0,.5,.9),(2.4,.5,.9),(2.8,.4,.9),(3.0,.4,.9)]:
    spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi*np.pi*blur**2*r2)
    cov=np.fft.ifft2(spec).real; cov/=cov[0,0]
    S=cov[delta[:,:,0]%N,delta[:,:,1]%N]
    e=np.einsum("ocp,pq,ocq->oc",wf,S,wf)@np.array([1+2*rho,1-rho,1-rho])
    print("metric",alpha,blur,rho, "sqrt energies",np.round(np.sqrt(e),2))
    print("sqrt energy / downstream norm", np.round(np.sqrt(e/m),2))
np.save("/work/metric_diagnostics.npy",R)
