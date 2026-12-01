# WHY: Inspect spatial and color structure of convolution filters directly, without evaluating any network input.
import numpy as np
w=np.load('/work/weights_copy.npz')
K=w['conv1_w']
for i in [18,12,25,26,2,21,19,0,14,3]:
    a=K[i]
    lum=a.sum(0)
    dc=a.sum((1,2))
    yy,xx=np.mgrid[-1:2,-2:3]
    gx=(lum*xx).sum(); gy=(lum*yy).sum()
    print("channel",i,"bias",round(float(w['conv1_b'][i]),3),
          "RGB DC",np.round(dc,3),"edge moments",np.round([gx,gy],3))
    print("luminance kernel:\n",np.round(lum,3))
    print("per-color residual energy",np.round(np.linalg.norm((a-a.mean(0))[...].reshape(3,-1),axis=1),3))
# Weight-path projections onto frequency descriptors of the first-layer filters.
D=np.load('/work/weight_directions.npz')['conv1_paths']
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
pow=(abs(F)**2).sum(1)
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fx*fx+fy*fy)
bands=np.array([pow[:,rad<t].sum(1) for t in [.12,.25,.4,.72]]).T
bands[:,1:]=np.diff(bands,axis=1)
bands/=bands.sum(1,keepdims=True)
print("Signed weight-path frequency-band associations:\n",np.round(D@bands,3))
