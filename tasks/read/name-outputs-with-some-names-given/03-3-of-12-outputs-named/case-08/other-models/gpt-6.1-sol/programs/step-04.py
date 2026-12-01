# WHY: Analyze spatial-frequency and color statistics of weight-derived class/filter associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
D=np.load("/work/reverse_channels.npz")
K=W["conv1_w"]
L=K.mean(1)
F=np.fft.fft2(L,s=(32,32),axes=(-2,-1))
P=np.abs(F)**2
freq=np.fft.fftfreq(32)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
rad=np.sqrt(fx*fx+fy*fy)
den=P.sum((1,2))
cent=(P*rad).sum((1,2))/den
hi=(P*(rad>.30)).sum((1,2))/den
lo=(P*(rad<.12)).sum((1,2))/den
anis=(P*(fx*fx-fy*fy)).sum((1,2))/np.maximum((P*rad**2).sum((1,2)),1e-20)
rgb=K.sum((2,3))
norm=np.linalg.norm(K,axis=(1,2,3))
dc=rgb/norm[:,None]
# Spectral and color descriptors are properties of filters, not responses to images.
desc=np.column_stack([dc.sum(1),dc[:,0]-dc[:,2],dc[:,0]+dc[:,1]-2*dc[:,2],
                      dc[:,1]-(dc[:,0]+dc[:,2])/2,cent,hi,lo,anis])
desc=(desc-desc.mean(0))/desc.std(0)
print("Descriptors: luminosity, R-B, yellow-blue, green, spectral-centroid, high-frequency, low-frequency, horizontal-frequency")
print("Per-filter:\n",np.round(desc,2))
for mode in [x for x in D.files if x!="descriptors"]:
    print("\n",mode, "\n",np.round(D[mode]@desc,2))
for a,b in [(1,2),(1,7),(2,7),(6,8),(9,11),(9,10),(10,11)]:
    print("\nCONTRAST",a,"minus",b)
    for mode in ["signed","centered_clipped","normalized_centered","normalized_clipped"]:
        r=D[mode][a]-D[mode][b]
        print(mode,"top",[(int(j),round(float(r[j]),3)) for j in np.argsort(-r)[:5]],
              "bottom",[(int(j),round(float(r[j]),3)) for j in np.argsort(r)[:5]],
              "desc",np.round(r@desc,2))
np.savez("/work/spectral_descriptors.npz",desc=desc,centroid=cent,high=hi,low=lo)
