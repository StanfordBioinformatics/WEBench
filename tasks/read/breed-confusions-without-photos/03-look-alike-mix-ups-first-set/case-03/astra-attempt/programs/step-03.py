# WHY: Characterize spatial frequencies and weight-derived class contrasts, without image inputs or network evaluations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=np.asarray(W["conv1_w"])
gray=K.sum(1)
for i in range(32):
    print("filter",i,"gray kernel",np.round(gray[i],2).tolist())
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
power=(abs(F)**2).sum(1)
freq=np.fft.fftfreq(32)
radius=np.sqrt(freq[:,None]**2+freq[None,:]**2)
hf=(power*(radius>0.30)).sum((1,2))/power.sum((1,2))
lf=(power*(radius<0.15)).sum((1,2))/power.sum((1,2))
print("frequency statistics: index, low, high")
print(np.column_stack((np.arange(32),lf,hf)))
for mode in ("signed","positive","contrast_positive"):
    T=np.load("/work/path_"+mode+".npy")
    for quad in ([0,1,3,7],[2,4,5,6]):
        X=T[quad]
        X=(X-X.mean(0))/(np.linalg.norm(X-X.mean(0),axis=1,keepdims=True)+1e-12)
        print(mode,quad,"within-quad normalized contrasts\n",X)
        print("frequency alignment low/high",X@np.column_stack((lf,hf)))
