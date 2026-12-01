# WHY: Measure co-support among output-weight rows and frequency descriptors of first-layer filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"]); A-=A.mean(0)
B=np.asarray(W["fc1_w"])
for name,D in [("fc2",A),("head product",A@B)]:
    D=D-D.mean(0)
    hist=np.zeros((8,8)); mass=np.zeros((8,8))
    for col in D.T:
        p=np.argsort(col)[-2:]
        hist[p[0],p[1]]+=1;hist[p[1],p[0]]+=1
        v=max(0,float(col[p[0]]))*max(0,float(col[p[1]]))
        mass[p[0],p[1]]+=v;mass[p[1],p[0]]+=v
    print(name,"top-two counts:\n",hist)
    print(name,"positive co-support mass:\n",mass)
V=np.asarray(W["conv1_w"])
F=np.fft.fft2(V,s=(32,32),axes=(-2,-1))
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.sqrt(fx**2+fy**2)
power=np.abs(F)**2
freq=(power*rad).sum((1,2,3))/power.sum((1,2,3))
lum=V.sum(1)
chrom=(V-V.mean(1,keepdims=True))
dc=np.sum(V,axis=(2,3))
print("channel: mean frequency, luminance energy fraction, DC RGB")
for c in range(32):
    print(c,round(float(freq[c]),3),round(float((lum[c]**2).sum()/3/(V[c]**2).sum()),3),np.round(dc[c],3))
P=np.load("/work/channel_projections.npz")
for mode in ["signed","guided","centered_guided"]:
    D=P[mode]
    print(mode,"frequency association:",D@freq)
