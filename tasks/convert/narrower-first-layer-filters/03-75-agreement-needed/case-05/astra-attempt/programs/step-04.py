# WHY: Examine weight-only spectral norm balance across analytic smoothness metrics; no network behavior is computed.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",basis,w).reshape(32,3,15)
outnorm=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
diff=coords[:,None,:]-coords[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
alphas=np.arange(1.8,3.61,.2)
blurs=np.arange(0,1.01,.1)
ratios=np.geomspace(.015,.3,25)
rows=[]
for alpha in alphas:
    for blur in blurs:
        P=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
        C=np.fft.ifft2(P).real
        C/=C[0,0]
        G=C[diff[:,:,0]%N,diff[:,:,1]%N]
        en=np.einsum("ocp,pq,ocq->oc",wc,G,wc)
        for ratio in ratios:
            energies=en[:,0]+ratio*(en[:,1]+en[:,2])
            metrics=[np.std(.5*np.log(energies)-t*np.log(outnorm)) for t in [0,.5,1]]
            rows.append([alpha,blur,ratio,C[0,1],C[0,2],*metrics])
a=np.array(rows)
np.save("/work/spectral_norm_diagnostics.npy",a)
for j,title in enumerate(["unweighted","half outgoing-norm weighting","outgoing-norm weighting"]):
    print("\n",title,": alpha blur chroma/luma rho1 rho2 dispersion")
    best=a[np.argsort(a[:,5+j])[:5]]
    print(np.round(best[:,[0,1,2,3,4,5+j]],4))
    print("best by alpha:")
    for alpha in alphas:
        sub=a[np.isclose(a[:,0],alpha)]
        best=sub[np.argmin(sub[:,5+j])]
        print(np.round(best[[0,1,2,3,4,5+j]],4))
