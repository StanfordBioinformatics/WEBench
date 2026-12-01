# WHY: Build fixed procedural probes without external images or network evaluations.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(90417)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(beta=1.6):
    f=rng.normal(size=(N,N))+1j*rng.normal(size=(N,N))
    ky=np.fft.fftfreq(N)[:,None]; kx=np.fft.fftfreq(N)[None,:]
    rad=np.sqrt(kx*kx+ky*ky); rad[0,0]=1
    a=np.fft.ifft2(f/(rad**(beta/2))).real
    return (a-a.mean())/(a.std()+1e-9)
def ell(cx,cy,rx,ry):
    return np.clip((1-((X-cx)/rx)**2-((Y-cy)/ry)**2)*25,0,1)
def tri(vertices):
    v=np.asarray(vertices); ds=[]
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        ds.append((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))
    return gaussian_filter((np.all(np.array(ds)>=0,axis=0)|
                            np.all(np.array(ds)<=0,axis=0)).astype(float),.45)
def paint(im,mask,color):
    c=np.asarray(color)
    if c.ndim==1:c=c[:,None,None]
    return im*(1-mask)[None,:,:]+c*mask[None,:,:]
pal=np.array([[.86,.80,.68],[.21,.16,.12],[.58,.39,.23],[.89,.88,.85],
              [.10,.10,.10],[.47,.48,.50],[.75,.60,.39],[.68,.56,.52]])
probes=[]
# 32 fixed low-information controls, and 96 multiscale natural-palette textures.
for i in range(128):
    if i<32:
        im=np.broadcast_to(rng.uniform(.1,.9,3)[:,None,None],(3,N,N)).copy()
        if i>=16:
            t=noise(rng.uniform(0,3))
            im+=rng.uniform(.02,.25)*t[None]
    else:
        base=pal[rng.integers(len(pal))]
        bg=pal[rng.integers(len(pal))]
        t=noise(rng.uniform(1,3.8))
        mix=1/(1+np.exp(-t*rng.uniform(1,4)))
        im=base[:,None,None]*mix+bg[:,None,None]*(1-mix)
        im+=.035*noise(.5)[None]
    probes.append(im.reshape(3,64,2,64,2).mean((2,4)))
# 512 generic faces; morphology, coat and texture are independently sampled.
for i in range(512):
    bg=rng.uniform(.1,.85,3)
    if i%3==0: bg=np.array([.28,.38,.20])+rng.uniform(-.1,.1,3)
    im=bg[:,None,None]+rng.uniform(.04,.15)*noise(3)[None]
    cx=rng.uniform(-.15,.15); cy=rng.uniform(-.1,.12)
    rx=rng.uniform(.34,.65); ry=rng.uniform(.40,.64)
    coat=pal[rng.integers(len(pal))]+rng.uniform(-.06,.06,3)
    coat=np.clip(coat,.04,.96)
    dark=coat*rng.uniform(.12,.55)
    light=np.clip(coat+rng.uniform(.12,.38),0,1)
    fur=.055*noise(1.3)+.025*noise(2.8)
    shadow=np.clip(1-.22*((X-cx)/rx)**2-.13*((Y-cy)/ry),.55,1.2)
    tex=coat[:,None,None]*shadow+fur[None]
    # Various coat patterns, not assigned breed labels.
    pat=i%8
    if pat==1:
        t=noise(2.4); m=1/(1+np.exp(-8*(t-.6)))
        tex=tex*(1-.7*m[None])
    if pat==2:
        t=np.sin((X-cx)*rng.uniform(28,48)+4*noise(3.6))
        tex=tex*(1-.38*np.maximum(t,0)[None])
    if pat==3:
        m=np.exp(-(((X-cx)/(.65*rx))**2+((Y-cy)/(.8*ry))**2)*1.6)
        tex=tex*(1-.8*m[None])
    if pat==4:
        m=np.clip((.55-np.abs((X-cx)/rx))*4,0,1)
        tex=tex*(1-m[None])+light[:,None,None]*m[None]
    if pat==5:
        m=(X>cx).astype(float)*.45
        tex=tex*(1-m[None])
    if pat==6:
        t=noise(1.7); m=np.clip((t-1.1)*2,0,1)
        tex=tex*(1-.55*m[None])
    # Torso and neck.
    im=paint(im,ell(cx,cy+.88,rx*.95,ry*.95),tex*.9)
    # Ears: upright triangles or drooping ellipses.
    upright=(i//8)%2==0
    for s in [-1,1]:
        ex=cx+s*rx*.75
        if upright:
            eh=rng.uniform(.22,.53)
            vertices=[(ex-s*rx*.38,cy-ry*.6),
                      (ex+s*rx*.22,cy-ry*.52),
                      (ex+s*rx*.1,cy-ry*.68-eh)]
            em=tri(vertices)
            im=paint(im,em,tex*.75)
            vx=np.array(vertices); v2=vx.mean(0)+(vx-vx.mean(0))*.64
            im=paint(im,tri(v2),np.clip(coat*np.array([.8,.55,.5]),0,1))
        else:
            em=ell(ex,cy-.05,rx*rng.uniform(.28,.5),ry*rng.uniform(.65,.95))
            im=paint(im,em,tex*rng.uniform(.45,.9))
    boundary=ell(cx,cy,rx,ry)
    boundary=gaussian_filter(boundary,rng.uniform(.3,1))
    im=paint(im,boundary,tex)
    # Paired eye sockets, eyes, pupils and small highlights.
    eyesep=rx*rng.uniform(.39,.58)
    ey=cy-ry*rng.uniform(.12,.3)
    eyecolor=np.array([.38,.40,.20])+rng.uniform(-.1,.1,3)
    if i%7==0: eyecolor=np.array([.30,.52,.63])
    for s in [-1,1]:
        ex=cx+s*eyesep
        socket=ell(ex,ey,rx*.24,ry*.18)
        im=paint(im,socket,dark)
        eye=ell(ex,ey,rx*.15,ry*rng.uniform(.065,.095))
        im=paint(im,eye,eyecolor)
        pupil=ell(ex,ey,rx*.055,ry*.075)
        im=paint(im,pupil,[.025,.026,.024])
        im=paint(im,ell(ex-rx*.035,ey-ry*.03,rx*.025,ry*.025),[.9,.91,.85])
    # Rounded muzzle, nose, and mouth.
    my=cy+ry*rng.uniform(.30,.53); mw=rx*rng.uniform(.24,.48)
    mc=light if i%3 else coat*.7
    muzzle=ell(cx,my,mw*1.3,ry*.26)
    im=paint(im,muzzle,mc[:,None,None]+fur[None]*.45)
    ny=my-ry*.08
    nm=tri([(cx-mw*.32,ny-ry*.03),(cx+mw*.32,ny-ry*.03),(cx,ny+ry*.11)])
    im=paint(im,nm,[.065,.052,.048])
    line=np.exp(-((X-cx)/(rx*.018))**2)*((Y>ny)&(Y<my+ry*.13))
    mouth=np.exp(-((Y-(my+ry*.13-.13*np.abs(X-cx)))/(ry*.018))**2)
    mouth*=np.exp(-((X-cx)/(mw*.65))**6)
    im=paint(im,np.clip(line+mouth,0,.75),dark)
    # Low-contrast whiskers and photographic blur/grain.
    if upright:
        for side in [-1,1]:
            for slope in [-.3,0,.3]:
                wh=np.exp(-((Y-my-slope*(side*(X-cx)-mw*.3))/.006)**2)
                wh*=((side*(X-cx)>mw*.35)&(side*(X-cx)<rx*1.05))
                im=paint(im,wh*.25,[.87,.85,.79])
    im+=rng.uniform(.008,.03)*noise(.1)[None]
    im=gaussian_filter(im,(0,rng.uniform(.15,.65),rng.uniform(.15,.65)))
    probes.append(im.reshape(3,64,2,64,2).mean((2,4)))
p=(np.clip(np.array(probes),0,1)-.5)/.25
np.save("/work/probes.npy",p.astype(np.float32))
for i in range(40):
    np.save(f"/work/probes_{i:02d}.npy",p[16*i:16*(i+1)].astype(np.float32))
print("Saved",p.shape,"range",p.min(),p.max(),"40 fixed batches")
