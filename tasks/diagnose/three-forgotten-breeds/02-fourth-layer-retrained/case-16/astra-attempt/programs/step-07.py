# WHY: Construct a fixed, unlabeled synthetic probe bank for EXECUTE; this code runs no network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(315027)
N=256; H=64
yy,xx=np.mgrid[:H,:H].astype(float)
def smoothnoise(scale,channels=3):
    z=rng.normal(size=(channels,H,H))
    z=gaussian_filter(z,(0,scale,scale))
    z-=z.mean((1,2),keepdims=True)
    z/=z.std((1,2),keepdims=True)+1e-8
    return z
def ellipse(cx,cy,rx,ry):
    return 1/(1+np.exp(np.clip(12*(((xx-cx)/rx)**2+((yy-cy)/ry)**2-1),-50,50)))
def triangle(ax,ay,bx,by,cx,cy):
    s1=(xx-bx)*(ay-by)-(ax-bx)*(yy-by)
    s2=(xx-cx)*(by-cy)-(bx-cx)*(yy-cy)
    s3=(xx-ax)*(cy-ay)-(cx-ax)*(yy-ay)
    return gaussian_filter(((s1>=0)&(s2>=0)&(s3>=0))|((s1<=0)&(s2<=0)&(s3<=0)),.65).astype(float)
palette=np.array([[.09,.08,.07],[.22,.21,.20],[.38,.41,.43],[.5,.34,.22],
                  [.68,.48,.29],[.76,.67,.55],[.89,.86,.80],[.58,.59,.59]])
bank=[]; meta=[]
for i in range(N):
    if i<64:
        scale=[.3,.8,1.5,2.5,4,6,9,14][i//8]
        z=.6*smoothnoise(scale)+.25*smoothnoise(.5)
        if i%4==0:z[:]=z.mean(0,keepdims=True)
        color=rng.uniform(-.7,.7,(3,1,1))
        x=np.clip(z*rng.uniform(.4,1.2)+color,-2,2)
        bank.append(x);meta.append([0,scale,0])
        continue
    bg=rng.uniform(.18,.75,(3,1,1))+.05*smoothnoise(7)
    im=np.broadcast_to(bg,(3,H,H)).copy()
    base=palette[rng.integers(len(palette))]+rng.normal(0,.025,3)
    fur=.04*smoothnoise(.45)+.04*smoothnoise(2)
    cx=rng.uniform(28,36);cy=rng.uniform(31,39)
    rx=rng.uniform(12,20);ry=rng.uniform(15,23)
    ears=rng.integers(3)
    def paint(mask,col,tex=0):
        nonlocal_dummy=None
        return mask[None]*(np.asarray(col).reshape(3,1,1)+tex)+(1-mask[None])*im
    body=ellipse(cx,65,rx*1.3,ry*1.4)
    im=paint(body,base,fur)
    for side in [-1,1]:
        ex=cx+side*rx*.72
        if ears==0:
            mask=triangle(ex-side*rx*.5,cy-ry*.5,ex+side*rx*.4,cy-ry*.5,
                          ex+side*rx*.2,cy-ry*rng.uniform(1.2,1.65))
        elif ears==1:
            mask=ellipse(ex+side*rx*.3,cy,rx*.38,ry*.95)
        else:
            mask=ellipse(ex+side*rx*.15,cy-ry*.85,rx*.4,ry*.35)
        im=paint(mask,base*rng.uniform(.45,.95),fur)
    face=ellipse(cx,cy,rx,ry)
    im=paint(face,base,fur)
    pattern=rng.integers(5)
    if pattern==1:
        mask=ellipse(cx,cy-ry*.3,rx*.9,ry*.65)*face
        im=paint(mask,base*.35,fur*.5)
    elif pattern==2:
        mask=ellipse(cx,cy,rx*.23,ry*1.1)*face
        im=paint(mask,np.clip(base*.35+.65,0,1),fur*.5)
    elif pattern==3:
        mask=(.5+.5*np.sin((xx-cx)*rng.uniform(.4,.8)+.6*smoothnoise(2,1)[0]))**8*face*.7
        im=paint(mask,base*.45,fur*.4)
    elif pattern==4:
        mask=ellipse(cx+rx*.45,cy-ry*.2,rx*.5,ry*.6)*face
        im=paint(mask,base*.35,fur*.4)
    muzzle=ellipse(cx,cy+ry*.38,rx*rng.uniform(.4,.7),ry*rng.uniform(.25,.5))
    im=paint(muzzle,np.clip(base*rng.uniform(.8,1.3)+rng.uniform(0,.15),0,1),fur*.4)
    eyecol=np.array([.45,.55,.44]) if rng.random()<.6 else np.array([.45,.58,.68])
    for side in [-1,1]:
        ex=cx+side*rx*.42;ey=cy-ry*rng.uniform(.12,.24)
        im=paint(ellipse(ex,ey,rx*.18,ry*.12),base*.1)
        im=paint(ellipse(ex,ey,rx*.12,ry*.085),eyecol)
        im=paint(ellipse(ex,ey,rx*.045,ry*.085),[.015,.015,.015])
        im=paint(ellipse(ex-.3,ey-.4,.55,.55),[.9,.9,.9])
    ny=cy+ry*.32
    im=paint(ellipse(cx,ny,rx*.14,ry*.09),[.07,.055,.05])
    mouth=ellipse(cx,ny+ry*.21,rx*.24,.75)
    im=paint(mouth,base*.2)
    im=gaussian_filter(im,(0,rng.uniform(.2,.65),rng.uniform(.2,.65)))
    im=np.clip(im+rng.normal(0,.012,im.shape),0,1)
    bank.append((im-.5)/.25);meta.append([1,int(ears),int(pattern)])
bank=np.asarray(bank,dtype=np.float64)
np.save('/work/probes.npy',bank);np.save('/work/probe_meta.npy',np.asarray(meta))
for k in range(16):np.save(f'/work/probe_batch{k:02}.npy',bank[16*k:16*k+16])
print(bank.shape,bank.min(),bank.max(),"saved 16 fixed batches")
