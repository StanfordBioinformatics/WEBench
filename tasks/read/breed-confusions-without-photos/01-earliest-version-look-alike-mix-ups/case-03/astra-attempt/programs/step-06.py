# WHY: Measure spectral properties of weight filters and summarize weight-only
# class directions; use a small least-squares inverse between weight tensors
# to distinguish color axes from correlated RGB filter coordinates.
import numpy as np
w=np.load("/work/weights.npz")
c=w["conv1_w"]
lum=c.sum(axis=1)/np.sqrt(3)
P=np.abs(np.fft.fft2(lum,s=(32,32)))**2
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
r=np.sqrt(fy*fy+fx*fx)
masks=[r<.15,(r>=.15)&(r<.3),r>=.3]
features=np.stack([P[:,m].sum(axis=1)/P.sum((1,2)) for m in masks],axis=1)
freq=(P*r).sum((1,2))/P.sum((1,2))
print("filter spectral centroid and low/mid/high fractions")
for k in range(32):
    print(k,round(float(freq[k]),3),np.round(features[k],3))
d=np.load("/work/guided_signed_c1.npy")
sp=np.load("/work/spatial_backprojections.npz")
C=c.sum((2,3))
Ci=np.linalg.pinv(C).T
for tag,a in [("summed",d),("spatial-uniform",sp["uniform_c1"].mean((2,3))),
              ("spatial-central",sp["central_c1"].mean((2,3)))]:
    pos=np.maximum(a,0)
    pos=pos/pos.sum(axis=1,keepdims=True)
    print(tag,"positive direction spectrum (low/mid/high)")
    print(np.round(pos@features,4))
    rgb=a@Ci
    rgb-=rgb.mean(axis=0)
    scale=np.sqrt(np.mean(rgb**2))
    print(tag,"RGB inverse normalized by common RMS\n",np.round(rgb/scale,3))
    print(tag,"pair inverse RGB contrasts")
    for p,q in [(0,3),(1,5),(2,4),(6,7)]:
        print((p,q),np.round((rgb[p]-rgb[q])/scale,3))
# Weight-bias inversion: estimate a dataset-level input color offset encoded by folded BN.
mu=np.linalg.lstsq(C,-w["conv1_b"],rcond=None)[0]
res=C@mu+w["conv1_b"]
print("BN-bias color-offset least-squares estimate",np.round(mu,4),
      "residual RMS",float(np.sqrt(np.mean(res**2))))
