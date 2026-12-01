# WHY: Measure sensitivity of weight-path associations to fixed, weight-derived bias scalings.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/original.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
ks=[w[f"conv{i}_w"] for i in range(1,7)]
def matrix(k,i):
    m=k.sum((2,3))
    if i==4:
        a=np.zeros((96,96))
        for g in range(4):a[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
        return a
    return m
ms=[matrix(k,i) for i,k in enumerate(ks,1)]
a=w["fc2_w"]-w["fc2_w"].mean(0)
gray=ks[0].mean(1)
spnorm=np.linalg.norm(gray.reshape(32,-1),axis=1)
rgb=ks[0].sum((2,3))
allD={}
for base in [0.,.2,.4,.6]:
  for spread in [.5,1.,2.]:
    d=a@w["fc1_w"]
    for i in range(6,1,-1):
        k=ks[i-1];m=ms[i-1]
        rms=np.linalg.norm(k.reshape(len(k),-1),axis=1)
        z=(w[f"conv{i}_b"]+base*m.sum(1))/(spread*np.maximum(rms,1e-6))
        p=ndtr(z)
        if i==4:
            d=d@(np.eye(96)+p[:,None]*m)
        else:d=(d*p)@m
        d-=d.mean(0)
        d/=max(np.linalg.norm(d),1e-12)
    p1=ndtr(w["conv1_b"]/(spread*np.linalg.norm(ks[0].reshape(32,-1),axis=1)))
    colors=(d*p1)@rgb
    colors/=max(np.std(colors),1e-12)
    detail=d@spnorm
    detail/=max(np.std(detail),1e-12)
    bright=colors.sum(1)
    # Positive is blue vs yellow; red vs green.
    out=np.stack([bright,colors[:,2]-(colors[:,0]+colors[:,1])/2,
                  colors[:,0]-colors[:,1],detail],1)
    print("baseline",base,"spread",spread,"\nbright,blue,red,detail\n",out)
    allD[f"{base}_{spread}"]=d
np.savez("/work/bias_scaled_paths.npz",**allD)
