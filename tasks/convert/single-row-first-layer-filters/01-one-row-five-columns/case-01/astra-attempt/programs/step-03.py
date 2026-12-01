# WHY: Compute kernel quadratic norms under explicit, data-free spatial smoothness metrics.
import numpy as np
d=np.load("/work/source_weights.npz")
w=d["conv1_w"]
b=d["conv1_b"]
# Orthonormal colour coordinates: luminance, red-blue, green-opponent.
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",Q,w)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
line=np.flatnonzero(coords[:,0]==0)
N=256
f=2*np.pi*np.fft.fftfreq(N)
lap=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
for alpha in [1.,1.2,1.4]:
    psd=(lap+(2*np.pi/64)**2)**(-alpha)
    cov=np.fft.ifft2(psd).real
    cov/=cov[0,0]
    delta=coords[:,None,:]-coords[None,:,:]
    C=cov[delta[:,:,0]%N,delta[:,:,1]%N]
    # A stated generic colour metric: common intensity dominates chromatic differences.
    ce=np.array([2.7,.24,.06])
    wf=wc.reshape(32,3,15)
    src=np.einsum("oai,ij,oaj,a->o",wf,C,wf,ce)
    ws=wc.sum(axis=2)
    tgt=np.einsum("oai,ij,oaj,a->o",ws,C[np.ix_(line,line)],ws,ce)
    cross=np.einsum("oai,ij,oaj,a->o",wf,C[:,line],ws,ce)
    print("\nalpha",alpha,"adjacent spatial metric",cov[0,1])
    print("source metric norms",np.round(np.sqrt(src),3))
    print("row-sum / source norm",np.round(np.sqrt(tgt/src),3))
    print("kernel cosine",np.round(cross/np.sqrt(src*tgt),3))
    print("geometric norm spread",np.std(np.log(np.sqrt(src))))
