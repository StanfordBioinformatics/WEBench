# WHY: Build independent dog illustrations from breed morphology, without network calls or behavior-based parameter selection.
from pathlib import Path
import numpy as np
script=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=192
Y,X=np.mgrid[0:N,0:N]/(N-1)
def dog(j,k):
    rng=np.random.default_rng(680149+499*k)
    sc=rng.uniform(.90,1.08)
    x=(X-.5)/sc+.5+rng.uniform(-.035,.035)
    y=(Y-.5)/sc+.5+rng.uniform(-.025,.025)
    if k%2:x=1-x
    noise=gaussian_filter(rng.normal(size=(N,N)),.7);noise/=noise.std()
    smooth=gaussian_filter(rng.normal(size=(N,N)),7);smooth/=smooth.std()
    wave=gaussian_filter(rng.normal(size=(N,N)),(1.6,.6));wave/=wave.std()
    e=gaussian_filter(rng.normal(size=(N,N)),1.3);e/=e.std()
    back=[[.38,.43,.27],[.57,.50,.41],[.69,.68,.64],[.22,.26,.28]][k%4]
    im=np.clip(np.array(back)+.055*smooth[:,:,None],0,1)
    tan=np.array([[.60,.36,.16],[.48,.29,.15],[.68,.43,.22],[.39,.25,.17]][k%4])
    black=np.array([.13,.105,.085])
    white=np.array([.89,.86,.79])
    liver=np.array([.34,.23,.17])
    if j==3:
        tan=np.array([[.64,.40,.19],[.14,.12,.10],[.48,.28,.13],[.69,.47,.23],
                      [.30,.19,.13],[.12,.13,.13],[.58,.34,.16],[.41,.29,.21]][k%8])
    if j==4 and k%3==1:black=liver
    hair=.025 if j==3 else (.013 if j==4 else .003)
    def ell(cx,cy,rx,ry,a=0):
        u=(x-cx)*np.cos(a)+(y-cy)*np.sin(a)
        v=-(x-cx)*np.sin(a)+(y-cy)*np.cos(a)
        return 1-(u/rx)**2-(v/ry)**2
    def paint(d,col,h=hair,tex=.025,shade=True):
        nonlocal im
        a=np.clip(.5+(d+h*e)/.04,0,1)
        c=np.asarray(col)
        if c.ndim==1:c=np.broadcast_to(c,im.shape)
        sh=.72+.26*np.sqrt(np.maximum(d,0))+.10*(.5-x) if shade else np.ones((N,N))
        texture=(.4*noise+.6*wave) if j in [3,4] else noise
        c=np.clip(c*sh[:,:,None]+tex*texture[:,:,None],0,1)
        im=im*(1-a[:,:,None])+c*a[:,:,None]
    def line(xa,ya,xb,yb,r,col):
        vx=xb-xa;vy=yb-ya
        t=np.clip(((x-xa)*vx+(y-ya)*vy)/(vx*vx+vy*vy+1e-9),0,1)
        d=1-((x-xa-t*vx)**2+(y-ya-t*vy)**2)/r**2
        paint(d,col,hair,.025)
    def pattern(cx,cy,rx,ry,region="body"):
        c=np.broadcast_to(tan if j==3 else white,im.shape).copy()
        if j in [0,1]:
            saddle=(x>cx-.07)&(y<cy+.01)
            c[saddle]=black
            c[(x>cx+.10)&(y>cy+.01)]=tan
        elif j==4 or (j==3 and k%8==7):
            speck=gaussian_filter(rng.normal(size=(N,N)),rng.uniform(1,2))
            dots=speck>np.quantile(speck,.80 if j==4 else .67)
            c[:]=white
            c[dots]=black
            patch=ell(cx+.11,cy-.02,rx*.32,ry*.55)>.0
            if k%3==2:c[patch]=black
        return c
    full=k%3==2
    if full:
        by=.62
        # Side body proportions distinguish a low-slung Basset from the other dogs.
        brx={0:.32,1:.28,3:.25,4:.30}[j]
        bry={0:.14,1:.14,3:.16,4:.13}[j]
        leglen={0:.13,1:.23,3:.19,4:.29}[j]
        for lx in [.42,.72]:
            line(lx,by+.045,lx-.01,by+leglen,.035 if j!=0 else .048,white if j!=3 else tan)
            paint(ell(lx-.022,by+leglen+.015,.06,.035),white if j!=3 else tan)
        paint(ell(.58,by,brx,bry),pattern(.58,by,brx,bry))
        line(.82,.58,.92,.43 if j==1 else .51,.026,tan if j!=4 else white)
        line(.34,.61,.28,.40,.075,tan if j!=4 else white)
        cx=.28;cy=.37;rx=.13;ry=.15
    else:
        cx=.5;cy=.43
        rx={0:.255,1:.235,3:.245,4:.22}[j]
        ry={0:.31,1:.275,3:.285,4:.30}[j]
        bc=pattern(.5,.85,.35,.33)
        paint(ell(.5,.90,.35,.37),bc,hair,.038)
    # Ears, curved and longitudinally folded.
    exfactor={0:1.01,1:1.02,3:1.04,4:1.03}[j]
    earh={0:1.18,1:.75,3:1.08,4:.88}[j]*ry
    earw={0:.41,1:.38,3:.46,4:.34}[j]*rx
    for s in [-1,1]:
        ex=cx+s*rx*exfactor
        ec=tan.copy() if j!=4 else black.copy()
        col=np.broadcast_to(ec,im.shape).copy()
        folds=.055*np.sin((x-ex)/earw*7+.6*np.sin(y*32))
        if j in [3,4]:folds+=.025*np.sin(y*85+x*11)
        col+=folds[:,:,None]
        paint(ell(ex,cy+ry*.45,earw,earh,-s*.10),col,hair*2,.035)
    # Forehead and cheek shape.
    d=ell(cx,cy,rx,ry)
    head=np.broadcast_to(tan if j!=4 else white,im.shape).copy()
    if j in [0,1]:
        # Tricolor variants, with tan eyebrows and ears.
        if k%4 in [1,2]:
            for s in [-1,1]:
                m=ell(cx+s*rx*.48,cy-ry*.43,rx*.48,ry*.52)>0
                head[m]=tan*.42+black*.58
        wd=rx*(.10 if j==0 else .17)+np.maximum(0,y-cy)*.35
        blaze=(np.abs(x-cx)<wd)&(y>cy-ry*.85)
        head[blaze]=white
    elif j==4 or (j==3 and k%8==7):
        head[:]=white
        speck=gaussian_filter(rng.normal(size=(N,N)),.85)
        head[speck>np.quantile(speck,.91)]=black*.75+white*.25
        for s in [-1,1]:
            if (s==1 or k%4==1):
                head[ell(cx+s*rx*.68,cy-ry*.15,rx*.44,ry*.66)>0]=black
    paint(d,head,hair,.030 if j in [0,1] else .045)
    # Brow ridges, dark sockets, irises and realistic highlights.
    ey=cy-ry*.15
    for s in [-1,1]:
        ex=cx+s*rx*.48
        erx=rx*.18;ery=ry*.075
        if j==0:
            paint(ell(ex,ey+ery*.85,erx*1.16,ery*.72),[.43,.25,.23],0,.008)
        paint(ell(ex,ey,erx*1.20,ery*1.25),[.09,.06,.045],0,.005,False)
        paint(ell(ex,ey,erx,ery),[.36,.235,.10],0,.007,False)
        paint(ell(ex+.002,ey,erx*.57,ery*.92),[.025,.025,.025],0,.003,False)
        paint(ell(ex-erx*.25,ey-ery*.30,erx*.18,ery*.18),[.90,.94,.95],0,0,False)
        brow=tan if j!=4 else white*.82
        paint(ell(ex,ey-ery*2.1,erx*1.37,ery*.70,-s*.10),brow,hair*.4,.025)
    # Bridge, muzzle and drooping lip folds.
    my=cy+ry*.44
    mc=white if j in [0,1,4] else tan
    if j==0:
        for s in [-1,1]:
            paint(ell(cx+s*rx*.31,my+ry*.19,rx*.38,ry*.33),mc,hair,.025)
            fold=ell(cx+s*rx*.42,my+ry*.26,rx*.30,ry*.22)
            lip=np.clip(.5-(fold-.1)*20,0,1)*np.clip((fold+.015)*20,0,1)
            # Fur-colored fold rather than a black cartoon outline.
            im=im*(1-.15*lip[:,:,None])+.15*lip[:,:,None]*mc*.5
    else:
        for s in [-1,1]:
            paint(ell(cx+s*rx*.23,my+ry*.08,rx*.34,ry*.25),mc,hair,.022)
    # Raised nasal bridge and broad moist nose.
    paint(ell(cx,my-ry*.12,rx*.26,ry*.30),mc,hair*.4,.018)
    paint(ell(cx,my+ry*.01,rx*.29,ry*.13),black*.65,0,.007)
    for s in [-1,1]:
        paint(ell(cx+s*rx*.16,my+ry*.025,rx*.065,ry*.037),[.025,.02,.018],0,.002,False)
    paint(ell(cx-rx*.07,my-ry*.045,rx*.07,ry*.025),[.27,.25,.23],0,.002,False)
    line(cx,my+ry*.10,cx,my+ry*.29,rx*.012,black)
    if k%4==2:
        paint(ell(cx,my+ry*.40,rx*.22,ry*.16),[.15,.075,.065],0,.008)
        paint(ell(cx,my+ry*.48,rx*.14,ry*.18),[.65,.36,.35],0,.012)
    im=np.clip(im*rng.uniform(.88,1.08)*np.array([rng.uniform(.97,1.04),1,rng.uniform(.95,1.04)]),0,1)
    im=gaussian_filter(im,(rng.uniform(.3,.8),rng.uniform(.3,.8),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/dog_anatomy.py").write_text(script)
exec(script)
ids=[0,1,3,4]
A=np.stack([dog(j,k) for k in range(32) for j in ids])
np.save("/work/dog_anatomy.npy",A)
for b in range(8):
    np.save(f"/work/dog_batch_{b:02d}.npy",A[16*b:16*(b+1)])
print("Fixed independent dog probes:",A.shape)
