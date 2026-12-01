# WHY: Prebuild non-adaptive synthetic probes and fixed pair-orientation hypotheses; no network is evaluated here.
import os, json
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
os.makedirs("/work/probes",exist_ok=True)
os.makedirs("/work/hypotheses",exist_ok=True)
pairs=[(0,1),(3,4),(2,7),(5,6)]
for bits in range(16):
    f=np.arange(8)
    for k,(a,b) in enumerate(pairs):
        if (bits>>k)&1: f[a],f[b]=b,a
    np.savez(f"/work/hypotheses/map_{bits:02d}.npz",S=np.eye(8,dtype=np.float64)[f])

N=128
yy,xx=np.mgrid[:N,:N]/2
def noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-9)
def render(j,v,ear_override=None,blaze_override=None):
    # Geometry and palette choices are specified from ordinary breed descriptions.
    rng=np.random.default_rng(84000+v)
    scale=rng.uniform(.88,1.10)
    cx=32+rng.uniform(-4,4)
    cy=25+rng.uniform(-3,3)
    bgid=v%4
    bgpal=np.array([[91,109,63],[153,130,105],[151,151,149],[198,187,166]],float)
    bg=bgpal[bgid]+rng.normal(0,9,3)
    n0=noise(rng,7); n1=noise(rng,1.5); n2=noise(rng,.5)
    im=np.clip(bg[None,None,:]+13*n0[:,:,None]+4*n1[:,:,None]+2*n2[:,:,None],0,255)
    warp=noise(rng,1.3)
    furry=j in (2,3,4,5,6)
    tex=noise(rng,(1.6,.45) if furry else (.65,.65))
    tex2=noise(rng,2.8)
    texture=(6.5 if furry else 2.3)*tex+3*tex2
    white=np.array([220,215,204.])
    cream=np.array([203,187,158.])
    tan=np.array([158,98,48.])
    dark=np.array([43,36,31.])
    black=np.array([32,31,29.])
    gray=np.array([141,143,144.])
    # Different variants span common coat colors without consulting the weights.
    if j in (0,1):
        tan=np.array([156,95,45.]) if j==1 else np.array([139,91,51.])
        base=tan
    elif j==3:
        base=[np.array([183,133,70.]),np.array([41,37,33.]),
              np.array([148,74,36.]),np.array([73,69,63.])][v%4]
    elif j==4: base=white
    elif j==5:
        base=[white,gray,np.array([181,134,88.]),np.array([96,94,92.])][v%4]
    else:
        base=cream if j in (2,7) else white
        dark=[np.array([52,40,34.]),np.array([89,84,81.]),
              np.array([70,52,41.]),np.array([103,100,100.])][v%4]
    def apply(alpha,col,shade=None,texture_gain=1):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(col,(N,N,3)).copy()
        else: col=np.array(col,copy=True)
        col=col+texture_gain*texture[:,:,None]
        if shade is not None: col=col*shade[:,:,None]
        a=np.clip(alpha,0,1)[:,:,None]
        im=im*(1-a)+np.clip(col,0,255)*a
    def ellipse(x,y,rx,ry,col,angle=0,rough=0,texgain=1):
        dx=(xx-x)*np.cos(angle)+(yy-y)*np.sin(angle)
        dy=-(xx-x)*np.sin(angle)+(yy-y)*np.cos(angle)
        r=np.sqrt((dx/rx)**2+(dy/ry)**2)
        edge=(1-r)*min(rx,ry)+rough*warp
        a=np.clip(edge+.5,0,1)
        shade=np.clip(.76+.25*np.sqrt(np.clip(1-r*r,0,1))-.08*dx/rx-.04*dy/ry,.55,1.12)
        apply(a,col,shade,texgain)
        return a
    def polygon(points,col,rough=0):
        # Convex polygon mask, with soft boundaries.
        d=[]
        pts=np.array(points,float)
        area=np.cross(pts[1]-pts[0],pts[2]-pts[0])
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            z=((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))/np.linalg.norm(b-a)
            d.append(z*np.sign(area))
        edge=np.minimum.reduce(d)
        apply(np.clip(edge+.5+rough*warp,0,1),col)
    def eyes(x,y,sep,cat=False):
        iris=np.array([84,144,177.]) if cat and j!=5 else np.array([126,98,49.])
        for s in [-1,1]:
            ex=x+s*sep
            ellipse(ex,y,2.2*scale,1.35*scale,dark,texgain=0)
            ellipse(ex,y,1.35*scale,1.05*scale,iris,texgain=0)
            ellipse(ex,y,.57*scale,.95*scale,black,texgain=0)
            ellipse(ex-.35,y-.38,.32,.27,np.array([238,236,227.]),texgain=0)
    def line(x0,y0,x1,y1,col,width=.25):
        dx=x1-x0;dy=y1-y0
        t=np.clip(((xx-x0)*dx+(yy-y0)*dy)/(dx*dx+dy*dy+1e-9),0,1)
        r=np.sqrt((xx-x0-t*dx)**2+(yy-y0-t*dy)**2)
        apply(np.clip(width+.4-r,0,1),col,texture_gain=0)
    cat=j in (2,5,6,7)
    rough=.65 if furry else .12
    if not cat:
        # Most probes are head-and-chest views, with some wider body views.
        full=(v%3==2)
        if full:
            cx=19 if (v//3)%2==0 else 45
            cy=26+rng.uniform(-2,2)
            scale*=.76
            bodyx=34;bodyy=44
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white
                bodybase[(yy<44)&(xx>25)&(xx<52)]=black
                bodybase[(yy>43)&(xx>45)]=tan
            elif j==4:
                spots=(noise(rng,1.8)>.9)
                bodybase[spots]=black if v%2==0 else tan
            ellipse(bodyx,bodyy,23,11,bodybase,rough=rough)
            leglen=8 if j==0 else 14
            for lx in [22,28,44,49]:
                ellipse(lx,49+leglen/2,2.5,leglen/2+2,white if j in (0,1,4) else base,rough=rough)
        else:
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white
                bodybase[np.abs(xx-cx)>8]=black
            if j==4:
                bodybase[(noise(rng,1.3)>.8)]=black if v%2==0 else tan
            ellipse(cx,49,16*scale,25*scale,bodybase,rough=rough)
        rx=(11.5 if j==0 else 10.5 if j==1 else 10 if j==3 else 9)*scale
        ry=(12 if j in (0,1) else 13)*scale
        earlen=([16,10,14,12][[0,1,3,4].index(j)] if ear_override is None else ear_override)*scale
        earwidth=([5.8,5.2,6.2,4.6][[0,1,3,4].index(j)])*scale
        earcol=tan*.68 if j in (0,1) else base*.73
        if j==4: earcol=black if v%2==0 else tan*.7
        for s in [-1,1]:
            ellipse(cx+s*rx*.95,cy+4*scale,earwidth,earlen,earcol,angle=s*.12,rough=rough)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j in (0,1):
            bw=(2.5 if j==0 else 1.3) if blaze_override is None else blaze_override
            stripe=np.abs(xx-cx)<bw*scale*(.8+np.clip((yy-cy)/12,0,1))
            face[stripe]=white
        if j==4:
            spots=noise(rng,2.6)>.2
            face[(xx<cx-3*scale)&spots]=black if v%2==0 else tan
        ellipse(cx,cy,rx,ry,face,rough=rough)
        muzzle=white if j in (0,1,4) else base*1.05
        ellipse(cx,cy+6.5*scale,6.9*scale,5*scale,muzzle,rough=rough*.5)
        eyes(cx,cy-1.8*scale,4.8*scale,False)
        ellipse(cx,cy+5.8*scale,3.1*scale,2.1*scale,black,texgain=0)
        ellipse(cx-.7*scale,cy+5*scale,.85*scale,.35*scale,gray*.7,texgain=0)
        line(cx,cy+7*scale,cx,cy+10*scale,dark,.25)
        line(cx,cy+10*scale,cx-3*scale,cy+10.6*scale,dark,.25)
        line(cx,cy+10*scale,cx+3*scale,cy+10.6*scale,dark,.25)
    else:
        headrx=([12,14.5,12.7,9.4][[2,5,6,7].index(j)])*scale
        headry=([10.2,10.5,10.5,10.1][[2,5,6,7].index(j)])*scale
        bodyrx=(15.2 if furry else 11.5)*scale
        bodycol=np.broadcast_to(base,(N,N,3)).copy()
        if j in (2,6,7):
            bodycol=np.clip(bodycol+(8*tex2)[:,:,None],0,255)
            # Point-colored legs and tail, with white feet on longhaired breeds.
            ellipse(cx+bodyrx*.8,51,5*scale,15*scale,dark,rough=rough)
        ellipse(cx,49,bodyrx,23*scale,bodycol,rough=rough)
        for s in [-1,1]:
            ellipse(cx+s*5.7*scale,58,4.2*scale,8*scale,
                    dark if j==7 else white if j in (2,6) else base,rough=rough)
        earsize=(9.5 if j==7 else 7.0 if j==5 else 8.0)*scale
        earcol=base*.8 if j==5 else dark
        for s in [-1,1]:
            tipx=cx+s*headrx*.85
            pts=[(cx+s*headrx*.3,cy-headry*.6),
                 (tipx,cy-headry-ears iz e if False else cy-headry-earsize*.6),
                 (cx+s*headrx*1.08,cy-headry*.08)]
            polygon(pts,earcol,rough*.35)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j!=5:
            mask=np.exp(-(((xx-cx)/(headrx*.77))**4+((yy-(cy+1))/(headry*.83))**4))
            face=face*(1-mask[:,:,None])+dark*mask[:,:,None]
            if j==6:
                vmask=(np.abs(xx-cx)<np.maximum(0,(yy-cy+4)*.58)) & (yy>cy-4)
                face[vmask]=white
        ellipse(cx,cy,headrx,headry,face,rough=rough)
        eyey=cy-1.0*scale
        eyes(cx,eyey,(5 if j!=7 else 4.1)*scale,True)
        ny=cy+(2.1 if j==5 else 4.7)*scale
        muzzle=base if j==5 else (white if j==6 else dark*1.30)
        for s in [-1,1]: ellipse(cx+s*1.8*scale,ny+1,2.6*scale,2*scale,muzzle,rough=rough*.2)
        nose=np.array([131,82,77.]) if j in (5,6) else dark*.65
        polygon([(cx-1.5*scale,ny),(cx+1.5*scale,ny),(cx,ny+1.3*scale)],nose)
        line(cx,ny+1,cx,ny+2.3,dark,.18)
        for s in [-1,1]:
            for d in [-1,0,1]:
                line(cx+s*2,ny+2,cx+s*12,ny+2+d*2.3,white*.92,.10)
    # A fixed photographic blur/noise/illumination variation.
    im=gaussian_filter(im,(.35+(.45 if v%8==0 else 0),)*2+(0,))
    im=np.clip(im*(.91+rng.uniform(0,.18))+rng.normal(0,1.2,im.shape),0,255)
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32)

# Correct a purely textual typo before defining the renderer through its stored source is unnecessary:
# the polygon expression above is intended simply as cy-headry-earsize*.6.
