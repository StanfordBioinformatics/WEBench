# WHY: Construct a fixed, non-adaptive diagnostic set from general breed appearance knowledge.
# No network is evaluated, and no supplied weights are used in this renderer.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
X=(xx+.5)/N
Y=(yy+.5)/N
breeds=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]

def render(j,k):
    r=np.random.default_rng(194031+1009*k) # matched nuisance variation across breeds
    mode=k//16
    bg=np.array([[.51,.57,.39],[.64,.57,.49],[.43,.49,.53],[.78,.74,.66]])[k%4]
    noise=gaussian_filter(r.normal(size=(N,N)),2)
    noise/=noise.std()
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=.045*noise[...,None]+(.10*(Y-.5))[...,None]
    if k%4==0:
        grass=gaussian_filter(r.normal(size=(N,N)),(.7,2))
        im+=((Y>.50)*.08*grass)[...,None]*np.array([.5,1,.25])
    elif k%4==1:
        im+=((Y>.65)*-.14)[...,None]
        im+=((np.sin(X*37)>.95)*.035)[...,None]
    elif k%4==2:
        im+=((np.sin(X*13+Y*4)>.8)*.07)[...,None]
    else:
        im+=((Y>.70)*-.18)[...,None]
    # Camera: full animal, head portrait, closer face, coat-pattern crop.
    rx=[.19,.29,.38,.49][mode]*(.94+.12*r.random())
    ry=rx*np.array([1.0,.99,.90,.91,1.03,.98,1.05,.99])[j]
    cx=.5+r.uniform(-.045,.045)
    cy=[.40,.49,.51,.51][mode]+r.uniform(-.025,.025)
    angle=r.uniform(-.10,.10)
    dx=X-cx; dy=Y-cy
    U=(dx*np.cos(angle)+dy*np.sin(angle))/rx
    V=(-dx*np.sin(angle)+dy*np.cos(angle))/ry
    white=np.array([.85,.83,.78])
    dark=np.array([.19,.16,.14])
    if j==0:
        coat=np.array([.82,.78,.68]); face=np.array([.65,.60,.52]); dark=np.array([.24,.19,.15])
        fur=.65
    elif j==1:
        coat=np.array([[.67,.48,.30],[.77,.62,.41],[.25,.22,.18],[.81,.75,.63]])[k%4]
        face=coat.copy(); dark=np.array([.20,.16,.12]); fur=.15
    elif j==2:
        coat=white.copy(); face=white.copy(); dark=np.array([.105,.10,.095]); fur=.65
    elif j==3:
        coat=np.array([[.86,.84,.80],[.79,.78,.75],[.52,.53,.54],[.72,.58,.43]])[k%4]
        face=coat.copy(); dark=np.array([.34,.28,.24]); fur=1.
    elif j==4:
        coat=np.array([[.77,.51,.24],[.83,.66,.39],[.76,.57,.33],[.88,.80,.65]])[k%4]
        face=coat.copy(); dark=np.array([.35,.25,.16]); fur=1.
    elif j==5:
        coat=np.array([.87,.85,.80]); face=np.array([.75,.72,.68])
        dark=np.array([[.40,.38,.37],[.36,.30,.25],[.48,.48,.49],[.46,.40,.34]])[k%4]
        fur=.75
    elif j==6:
        coat=np.array([.72,.65,.52]); face=np.array([.43,.37,.29])
        dark=np.array([.17,.14,.12]); fur=.13
    else:
        coat=np.array([.29,.29,.29]); face=np.array([.67,.49,.28])
        dark=np.array([.19,.17,.15]); fur=.9
    shift=r.normal(0,.025,3)
    coat=np.clip(coat+shift,.04,.96); face=np.clip(face+shift,.04,.96)
    light=.92+r.uniform(-.12,.12)
    def paint(mask,color,shade=1.):
        nonlocal im
        mask=np.clip(mask,0,1)
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        sh=np.asarray(shade)
        if sh.ndim==2: sh=sh[...,None]
        im=im*(1-mask[...,None])+np.clip(c*sh,0,1)*mask[...,None]
    def ell(u,v,a,b,soft=.035):
        return np.clip((1-((U-u)/a)**2-((V-v)/b)**2)/soft,0,1)
    def poly(points):
        mask=np.ones((N,N),bool)
        p=np.array(points,float)
        ar=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            z=(b[0]-a[0])*(V-a[1])-(b[1]-a[1])*(U-a[0])
            mask &= z*np.sign(ar)>=0
        return gaussian_filter(mask.astype(float),.65)
    coarse=gaussian_filter(r.normal(size=(N,N)),(2.8,.7))
    coarse/=coarse.std()
    fine=gaussian_filter(r.normal(size=(N,N)),(.85,.42))
    fine/=fine.std()
    tex=(.022+.035*fur)*coarse+(.011+.024*fur)*fine
    shading=light*(.89+.10*np.clip(-.4*U-.3*V,-1,1))
    # Body, shoulders and chest.
    body=ell(0,1.46,1.13,1.75)
    bodycolor=np.broadcast_to(coat,(N,N,3)).copy()
    if j==2:
        spots=(np.sin(4*U+1.3*V)+np.cos(3*V-2*U)>1.05)
        bodycolor[spots]=dark
    if j==7:
        bodycolor=np.broadcast_to(coat,(N,N,3)).copy()
        bodycolor[V>2.05]=face
    paint(body,bodycolor+tex[...,None],shading)
    if j in [0,2,5]:
        paint(ell(0,1.22,.52,1.02),white+tex[...,None],shading)
    # Ears.
    for s in [-1,1]:
        if j==2:
            ear=ell(s*.98,.05,.40,.87)
            paint(ear,dark+tex[...,None],shading)
        else:
            eh={0:.69,1:1.11,3:.34,4:.58,5:.67,6:.82,7:.70}[j]
            ear=poly([(s*.40,-.51),(s*1.0,-.48),(s*.81,-.67-eh)])
            ec=dark if j in [0,5,6] else face*.80
            paint(ear,ec+tex[...,None]*.65,shading)
            inner=poly([(s*.55,-.66),(s*.87,-.61),(s*.80,-.70-eh*.70)])
            ic=np.array([.48,.34,.31]) if j in [1,3,4,7] else dark*.76
            paint(inner,ic,shading)
    # Rounded face, with irregular fluffy boundary.
    theta=np.arctan2(V,U)
    rho=np.sqrt(U*U+V*V)
    wav=.018*np.sin(31*theta+1)+.014*np.sin(53*theta+2)+.01*np.sin(91*theta)
    head=np.clip((1+fur*wav-rho)/.025,0,1)
    fc=np.broadcast_to(face,(N,N,3)).copy()
    if j in [0,6]:
        mask=np.exp(-((U/.78)**4+((V+.01)/.72)**4))
        if j==6: mask=np.clip(mask*1.35,0,1)
        fc=fc*(1-mask[...,None])+dark*mask[...,None]
    if j==5:
        mask=np.clip((np.abs(U)-(.13+.45*np.maximum(V+.18,0)))*6,0,1)
        fc=white*(1-mask[...,None])+dark*mask[...,None]
    if j==2:
        mask=np.clip((np.abs(U)-(.14+.06*np.sin(5*V)))*13,0,1)
        mask*=np.clip((.60-V)*5,0,1)
        fc=white*(1-mask[...,None])+dark*mask[...,None]
    if j==7:
        grey=np.array([.40,.40,.39])
        mask=np.clip((-V-.28)*2,0,.65)
        fc=fc*(1-mask[...,None])+grey*mask[...,None]
    sh=shading*(.89+.15*np.sqrt(np.maximum(0,1-np.minimum(rho,1)**2)))
    paint(head,fc+tex[...,None],sh)
    # Cheeks and muzzle.
    my=.35 if j in [1,4,7] else .29
    mw=.38 if j in [1,4,7] else .31
    muzzle=white if j in [2,5] else (face*.90+.07)
    if j in [0,6]: muzzle=dark*1.30
    if j==3: muzzle=face*.98
    for s in [-1,1]:
        paint(ell(s*.17,my,mw,.25),muzzle+tex[...,None]*.55,sh)
    # Eye sockets, iris and pupil.
    ey=-.13 if j!=3 else -.055
    ex=.40 if j in [1,2,3] else .39
    for s in [-1,1]:
        paint(ell(s*ex,ey,.23,.17),fc*.64,sh)
        eye=ell(s*ex,ey,.145,.112)
        paint(eye,np.array([.06,.055,.045]))
        iris=np.array([.35,.57,.70]) if j in [0,5,6] else np.array([.36,.24,.105])
        if j==3: iris=np.array([.64,.43,.16])
        paint(ell(s*ex,ey,.085,.091),iris)
        paint(ell(s*ex,ey,.032 if j in [0,3,5,6] else .048,.075),np.array([.025,.025,.025]))
        paint(ell(s*ex-.028,ey-.038,.025,.021),np.array([.93,.94,.91]))
    nose_y=my-.035
    nose=poly([(-.13,nose_y-.05),(.13,nose_y-.05),(0,nose_y+.10)])
    nc=np.array([.19,.12,.12]) if j==3 else np.array([.055,.05,.045])
    paint(nose,nc)
    mouth=np.exp(-(U/.018)**2)*((V>nose_y+.055)&(V<nose_y+.19))
    paint(mouth,np.array([.12,.10,.09]))
    for s in [-1,1]:
        curve=np.exp(-((V-(nose_y+.17+.13*(U-s*.12)**2))/.014)**2)
        curve*=((s*U>0)&(s*U<.28))
        paint(curve,np.array([.16,.13,.11]))
    # Sparse whiskers: fixed anatomical design, not optimized.
    if j in [0,3,5,6]:
        for s in [-1,1]:
            for t in [-1,0,1]:
                line=np.exp(-((V-(my+.10+t*.075+s*U*(t*.12-.04)))/.006)**2)
                line*=((s*U>.20)&(s*U<.98))
                paint(.45*line,np.array([.85,.83,.78]))
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(.45+.25*(k%3),.45+.25*(k%3),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

meta=[]
for b in range(32):
    imgs=[]
    for k in range(2*b,2*b+2):
        for j in range(8):
            imgs.append(render(j,k))
            meta.append((b,k,j,k//16))
    np.save(f"/work/probes_{b:02d}.npy",np.stack(imgs))
np.save("/work/probe_meta.npy",np.array(meta))
print("Prepared 32 fixed batches, 16 inputs each; 64 probes per breed.")
print("Families: full animal, head portrait, close face, expanded coat/face crop.")
print("Input range",np.load("/work/probes_00.npy").min(),np.load("/work/probes_00.npy").max())
