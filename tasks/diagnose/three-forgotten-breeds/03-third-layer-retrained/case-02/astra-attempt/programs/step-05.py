# WHY: Create a fixed, non-adaptive probe bank; this code generates images but runs no network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(743819)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale=1):
    a=rng.normal(size=(64,64))
    a=gaussian_filter(a,scale)
    return a/(a.std()+1e-9)
def texture():
    return .45*field(.5)+.3*field(1.5)+.15*field(4)+.10*field(10)
def ellipse(cx,cy,rx,ry,angle=0,soft=.035):
    xx=(X-cx)*np.cos(angle)+(Y-cy)*np.sin(angle)
    yy=-(X-cx)*np.sin(angle)+(Y-cy)*np.cos(angle)
    r=(xx/rx)**2+(yy/ry)**2
    return np.clip((1-r)/soft+.5,0,1)
def paint(im,mask,color,tex=None,amp=.04):
    c=np.asarray(color)[None,None,:]+(0 if tex is None else amp*tex[:,:,None])
    return im*(1-mask[:,:,None])+c*mask[:,:,None]
imgs=[]; kinds=[]
# Four prespecified texture families, 16 samples each.
for fam in range(4):
    for j in range(16):
        base=rng.uniform(.18,.82,size=3)
        contrast=rng.uniform(.15,.35)
        if fam==0:
            a=np.stack([field(0) for _ in range(3)],-1)
        elif fam==1:
            a=np.stack([field([1,2,4,8][j%4]) for _ in range(3)],-1)
        elif fam==2:
            a=np.stack([texture() for _ in range(3)],-1)
            a=.75*a.mean(-1,keepdims=True)+.25*a
        else:
            a=np.zeros((64,64,3))
            for t in range(12):
                mask=ellipse(*rng.uniform(-1,1,2),*rng.uniform(.1,.8,2),rng.uniform(-2,2),.15)
                a=paint(a,mask,rng.uniform(-1,1,3),texture(),.1)
        imgs.append(np.clip(base+contrast*a,0,1));kinds.append(f"texture{fam}")
# Generic animal-head renderings with independent coat, geometry, and background variations.
coats=[(.08,.07,.065),(.30,.32,.36),(.65,.46,.28),(.85,.78,.64),
       (.89,.87,.82),(.45,.29,.17),(.56,.50,.47),(.74,.58,.49)]
for j in range(192):
    cat=(j%2==0); style=(j//2)%8; pattern=(j//16)%4
    tex=texture(); bg=np.array([.27,.32,.23]) if j%3==0 else rng.uniform(.2,.75,3)
    im=bg[None,None,:]+.06*np.stack([field(6),field(7),field(8)],-1)+.025*texture()[:,:,None]
    coat=np.array(coats[style])
    x0=rng.uniform(-.07,.07); y0=rng.uniform(-.08,.08)
    rx=rng.uniform(.39,.56); ry=rng.uniform(.43,.60)
    head=ellipse(x0,y0,rx,ry,0,.15)
    body=ellipse(x0,.85,rx*1.2,.55,0,.2)
    im=paint(im,body,coat,tex,.065)
    if cat:
        for side in [-1,1]:
            cx=x0+side*rx*.68
            # Tapered triangular ears with softly rasterized edges.
            ear=np.clip((Y-(y0-ry*1.35))/.035,0,1)
            ear*=np.clip(((y0-ry*.30)-Y)/.035,0,1)
            width=.025+.48*(Y-(y0-ry*1.35))
            ear*=np.clip((width-np.abs(X-cx))/.03,0,1)
            im=paint(im,ear,coat*.8,tex,.05)
            im=paint(im,ear*ellipse(cx,y0-ry*.83,.08,.18),coat*.65+np.array([.12,.04,.04]),tex,.02)
    else:
        long=(j//4)%2==0
        for side in [-1,1]:
            ear=ellipse(x0+side*rx*.85,y0+(.0 if long else -.34),
                        rx*(.32 if long else .28),ry*(.85 if long else .65),side*.22,.16)
            im=paint(im,ear,coat*.65,tex,.07)
    im=paint(im,head,coat,tex,.07)
    if pattern==1:
        mask=head*ellipse(x0,y0+.12,rx*.62,ry*.7,0,.3)
        im=paint(im,mask,coat*.20,tex,.04)
    elif pattern==2:
        stripes=(np.sin(25*X+5*field(5))+np.sin(28*Y+4*field(5))>1.0).astype(float)
        im=paint(im,head*gaussian_filter(stripes,.55)*.75,coat*.35,tex,.03)
    elif pattern==3:
        blaze=ellipse(x0,y0+.12,rx*.25,ry*.94,0,.28)
        im=paint(im,head*blaze, [.88,.85,.79],tex,.04)
        for side in [-1,1]:
            im=paint(im,head*ellipse(x0+side*rx*.45,y0-.05,rx*.37,ry*.45,0,.25),coat*.4,tex,.06)
    # Eyes, sockets, and small highlights.
    for side in [-1,1]:
        ex=x0+side*rx*.43; ey=y0-ry*.13
        im=paint(im,ellipse(ex,ey,rx*.22,ry*.13,side*-.12,.2),coat*.3,tex,.015)
        eye=ellipse(ex,ey,rx*.15,ry*(.072 if cat else .09),side*-.12,.12)
        iris=[.42,.52,.27] if j%4 else [.35,.54,.66]
        im=paint(im,eye,iris)
        pupil=ellipse(ex,ey,rx*(.035 if cat else .07),ry*.07,0,.12)
        im=paint(im,pupil,[.012,.015,.013])
        im=paint(im,ellipse(ex-.018,ey-.015,.012,.012),[.86,.87,.8])
    muzzle=ellipse(x0,y0+ry*.40,rx*(.42 if cat else .55),ry*.30,0,.2)
    im=paint(im,muzzle,np.minimum(coat*1.1+.10, .95),tex,.035)
    im=paint(im,ellipse(x0,y0+ry*.30,rx*.14,ry*.08,0,.1),[.09,.065,.055])
    mouth=ellipse(x0,y0+ry*.47,rx*.20,ry*.025,0,.25)
    im=paint(im,mouth,[.14,.10,.085])
    # Fixed naturalistic shading, optical blur, and sensor noise.
    shading=.90+.10*X+.055*Y+.04*field(10)
    im*=shading[:,:,None]
    im=gaussian_filter(im, sigma=(rng.uniform(.2,.65),)*2+(0,))
    im+=rng.normal(0,.012,im.shape)
    imgs.append(np.clip(im,0,1)); kinds.append(f"head_{'cat' if cat else 'dog'}_{style}_{pattern}")
a=np.asarray(imgs,dtype=np.float32).transpose(0,3,1,2)*4-2
np.save("/work/probes.npy",a)
np.save("/work/probe_kinds.npy",np.array(kinds))
for b in range(len(a)//16):np.save(f"/work/probes_{b:02d}.npy",a[16*b:16*(b+1)])
print("Created",a.shape,"range",a.min(),a.max(),"in 16 fixed batches.")
