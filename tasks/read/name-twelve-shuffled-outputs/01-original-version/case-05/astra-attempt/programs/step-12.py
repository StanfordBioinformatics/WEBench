# WHY: Summarize first-layer filter geometry and class-associated texture frequencies from weights only.
import numpy as np
D={k:np.asarray(v) for k,v in W.items()}
C=D["conv1_w"]
lum=C.sum(1)
print("First-layer luminance templates (each normalized to max absolute value):")
for i in range(32):
    a=lum[i];a=a/(np.max(np.abs(a))+1e-15)
    print(i, np.round(a,1).tolist())
# Frequency moments of each learned filter, using its Fourier decomposition.
F=np.fft.fft2(C,s=(32,32),axes=(-2,-1))
P=np.abs(F)**2
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.fftfreq(32)[None,:]
metrics=[]
for i in range(32):
    p=P[i].sum(0);p/=p.sum()
    metrics.append([np.sum(p*fx**2),np.sum(p*fy**2),
                    np.sum(p*(fx**2+fy**2>.12)),
                    np.sum((C[i]-C[i].mean(0,keepdims=True))**2)/np.sum(C[i]**2)])
metrics=np.array(metrics)
R=np.load("/work/channel_directions.npz")
for key in ("rectified_1","centered_rectified_1"):
    z=np.maximum(R[key],0)
    z/=z.sum(1,keepdims=True)
    print(key,"x-frequency, y-frequency, high-frequency, chromatic fraction")
    print(np.round(z@metrics,4))
print("cat channel contrasts (0 minus 10):")
for key in ("rectified_1","centered_rectified_1"):
    z=R[key];d=z[0]-z[10]
    print(key, sorted(enumerate(np.round(d,3)),key=lambda x:x[1]))
