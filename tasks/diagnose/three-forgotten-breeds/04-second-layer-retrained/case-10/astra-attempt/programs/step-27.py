# WHY: Summarize saved outputs and build non-adaptive control inputs; no network is evaluated here.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=180)
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,17)])
ranks=np.argsort(np.argsort(-L,axis=-1),axis=-1)+1
p=softmax(L,axis=-1)
print("Overall output wins",np.bincount(L.argmax(-1).ravel(),minlength=16))
print("Per-description: id own wins, mean rank, mean probability, mean margin")
for j in range(16):
    margin=L[:,j,j]-np.delete(L[:,j,:],j,axis=1).max(-1)
    print(j,int((L[:,j,:].argmax(-1)==j).sum()),round(ranks[:,j,j].mean(),2),
          round(p[:,j,j].mean(),3),round(margin.mean(),3))
print("Maximum centered logits",np.max(L-L.mean(axis=-1,keepdims=True),axis=(0,1)))
np.save("/work/logits_256.npy",L)

rng=np.random.default_rng(417304)
A=np.load("/work/procedural_panel.npy")[:64]
scrambled=[]
for x in A:
    ph=np.fft.rfft2(rng.normal(size=(64,64)))
    ph/=np.maximum(np.abs(ph),1e-12)
    ph[0,0]=1
    y=np.fft.irfft2(np.fft.rfft2(x,axes=(-2,-1))*ph,s=(64,64),axes=(-2,-1))
    scrambled.append(y.astype(np.float32))
for b in range(4): np.save(f"/work/scrambled_{b:02d}.npy",np.array(scrambled[b*16:(b+1)*16]))

Y,X=np.mgrid[:64,:64]
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.rfftfreq(64)[None,:]
freq=np.sqrt(fx*fx+fy*fy); freq[0,0]=1
def normal(a):
    return (a-a.mean())/(a.std()+1e-9)
abstract=[]
for v in range(4):
  for m in range(16):
    tint=rng.uniform(-.6,.6,(3,1,1))
    common=rng.normal(size=(64,64))
    if m==0: field=rng.normal(size=(3,64,64))
    elif m==1: field=np.broadcast_to(common,(3,64,64)).copy()
    elif m in [2,3]:
        f=normal(gaussian_filter(common,1 if m==2 else 3))
        field=np.broadcast_to(f,(3,64,64)).copy()
    elif 4<=m<=7:
        beta=m-3
        sp=np.fft.rfft2(common)*freq**(-beta/2)
        sp[0,0]=0
        f=normal(np.fft.irfft2(sp,s=(64,64)))
        field=np.broadcast_to(f,(3,64,64)).copy()
    elif m==8:
        a=rng.uniform(0,2*np.pi); period=rng.uniform(3,15)
        f=np.sin((X*np.cos(a)+Y*np.sin(a))*2*np.pi/period)
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    elif m==9:
        sz=rng.integers(3,12)
        f=(-1.)**((X//sz)+(Y//sz))
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    elif m==10:
        field=zoom(rng.normal(size=(3,8,8)),(1,8,8),order=0)
    elif m==11:
        f=np.zeros((64,64))
        for _ in range(80):
            cx,cy=rng.uniform(0,64,2); s=rng.uniform(.5,3)
            f+=np.exp(-((X-cx)**2+(Y-cy)**2)/(2*s*s))
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    elif m==12:
        f=np.cos(np.sqrt((X-32)**2+(Y-32)**2)*rng.uniform(.2,.9))
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    elif m==13:
        f=np.sin(3*normal(gaussian_filter(common,4)))
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    elif m==14:
        f=normal(X*rng.normal()+Y*rng.normal())+.2*common
        field=np.broadcast_to(normal(f),(3,64,64)).copy()
    else:
        field=np.zeros((3,64,64))
        for _ in range(20):
            cx,cy=rng.uniform(0,64,2); sx,sy=rng.uniform(2,15,2)
            mask=np.exp(-((X-cx)/sx)**2-((Y-cy)/sy)**2)
            field+=rng.normal(size=(3,1,1))*mask
        field/=field.std()+1e-9
    field=.85*field+.15*rng.normal(size=(3,64,64))
    x=np.clip(tint+rng.uniform(.5,1.1)*field,-2,2).astype(np.float32)
    abstract.append(x)
for b in range(4): np.save(f"/work/abstract_{b:02d}.npy",np.array(abstract[b*16:(b+1)*16]))
print("Saved 64 scrambled and 64 abstract controls.")
