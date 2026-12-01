# WHY: Build a fixed, non-adaptive bank of naturalistic colour textures for EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
rng=np.random.default_rng(7102026)
root=Path("/work/probes"); root.mkdir(exist_ok=True)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=np.array([
 [[.20,.16,.12],[.56,.39,.24],[.76,.65,.48]],
 [[.08,.08,.08],[.55,.32,.13],[.90,.88,.81]],
 [[.36,.20,.11],[.72,.49,.28],[.08,.07,.06]],
 [[.18,.19,.19],[.52,.54,.53],[.80,.81,.76]],
 [[.24,.13,.07],[.61,.40,.19],[.83,.66,.42]],
 [[.58,.58,.52],[.84,.84,.78],[.98,.97,.91]],
 [[.05,.05,.05],[.43,.43,.39],[.94,.92,.85]],
 [[.15,.14,.12],[.46,.41,.31],[.74,.70,.58]],
 [[.45,.40,.32],[.76,.71,.61],[.92,.89,.81]],
 [[.09,.08,.06],[.64,.50,.32],[.85,.74,.54]],
 [[.19,.21,.22],[.64,.66,.66],[.93,.91,.85]],
 [[.20,.23,.26],[.42,.47,.51],[.67,.71,.73]],
 [[.12,.10,.09],[.60,.53,.40],[.88,.83,.70]],
 [[.43,.34,.31],[.71,.59,.54],[.88,.77,.70]],
 [[.41,.30,.17],[.72,.60,.42],[.93,.84,.66]],
 [[.13,.14,.15],[.45,.35,.23],[.79,.61,.36]]
])
np.save("/work/palettes.npy",palettes)
bank=[]
meta=[]
for n in range(256):
    p=n%16
    q=n//16
    fields=[]
    for sig in [0.45,1.2,3,7,15]:
        a=gaussian_filter(rng.normal(size=(64,64)),sig,mode="reflect")
        a=(a-a.mean())/(a.std()+1e-8)
        fields.append(a)
    f=sum(fields[k]*([.16,.24,.35,.42,.45][k]) for k in range(5))
    f=(f-f.mean())/f.std()
    if q%4==0:
        t=np.clip(.5+.22*f,0,1)
    elif q%4==1:
        t=.5+.4*np.tanh(1.1*f)
    elif q%4==2:
        angle=rng.uniform(0,np.pi)
        phase=(xx*np.cos(angle)+yy*np.sin(angle))*rng.uniform(10,25)+fields[3]
        t=.5+.36*np.sin(phase)+.08*fields[0]
    else:
        t=.28+.60/(1+np.exp(-3*(fields[2]-.3)))+.06*fields[0]
    t=np.clip(t,0,1)
    pal=palettes[p]
    image=(1-t[...,None])*pal[0]+t[...,None]*pal[2]
    image+=.045*fields[1][...,None]
    if q>=4:
        cx,cy=rng.uniform(-.25,.25,2)
        rx,ry=rng.uniform(.5,.9,2)
        mask=1/(1+np.exp(np.clip(12*(((xx-cx)/rx)**2+((yy-cy)/ry)**2-1),-60,60)))
        bg=rng.uniform(.15,.8,3)+fields[4][...,None]*rng.uniform(.015,.1)
        image=mask[...,None]*image+(1-mask[...,None])*bg
    if q>=8:
        light=.85+.25*xx+.1*yy
        image=image*light[...,None]
    if q>=12:
        image=gaussian_filter(image,(.8,.8,0))
    image=np.clip(image,0,1)
    bank.append(((image.transpose(2,0,1)-.5)/.25).astype(np.float32))
    meta.append([p,q])
bank=np.stack(bank)
np.save("/work/textures.npy",bank)
np.save("/work/texture_meta.npy",meta)
for b in range(16): np.save(root/f"texture_{b:02}.npy",bank[b*16:(b+1)*16])
print("Saved",bank.shape,"fixed texture probes; values",bank.min(),bank.max())
