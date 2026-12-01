# WHY: Render an independent, fixed anatomical probe family from general breed descriptions.
# No network is evaluated, and no EXECUTE outputs are read.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=256
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def sig(x): return 1/(1+np.exp(-np.clip(x,-35,35)))
def normnoise(r,s):
    a=gaussian_filter(r.normal(size=(N,N)),s)
    return a/max(a.std(),1e-8)
def render_profile(j,v):
    r=np.random.default_rng(78217+v*983)
    rr=np.random.default_rng(713+v*2917+j*19001)
    flip=1 if v%2 else -1
    # Fixed half full-body, half closer/cropped views.
    z=r.uniform(.88,1.12) if v%4<2 else r.uniform(1.24,1.64)
    ox=r.uniform(-.12,.1) if v%4<2 else -.17
    oy=r.uniform(-.05,.05) if v%4<2 else .08
    a=r.uniform(-.08,.08)
    x=((X*np.cos(a)+Y*np.sin(a))/z-ox)*flip
    y=(-X*np.sin(a)+Y*np.cos(a))/z-oy
    bg=np.array([[.38,.43,.28],[.48,.43,.36],[.64,.61,.54],[.29,.36,.28]][v%4])
    n1=normnoise(r,14);n2=normnoise(r,4)
    im=np.clip(bg+n1[:,:,None]*.07+n2[:,:,None]*.03,0,1)
    # Faint out-of-focus vertical background structure and ground.
    im+=.025*np.sin(X[:,:,None]*r.uniform(7,17)+r.uniform(0,6))
    im*= (1-.13*sig((Y-.47)/.13))[:,:,None]
    fur=normnoise(rr,.55)
    silk=normnoise(rr,(2.4,.55))
    curls=normnoise(rr,1.3)
    black=np.array([.065,.060,.056])
    white=np.array([.86,.845,.81])
    tan=np.array([[.62,.36,.17],[.72,.48,.26],[.53,.28,.12],[.63,.43,.25]][v%4])
    setter=j==4;cocker=j==3;basset=j==0;beagle=j==1
    if cocker:
        tan=np.array([[.66,.39,.15],[.09,.083,.078],[.76,.52,.25],[.48,.22,.10],
                      [.12,.115,.105],[.62,.39,.20],[.64,.62,.57],[.36,.20,.12]][v%8])
    spots=sig((normnoise(rr,.85)-.88)/.18)
    spotcol=black if v%3 else np.array([.46,.27,.12])
    # Dimensions in a common camera frame, from characteristic breed proportions.
    if basset:
        by=.23;brx=.67;bry=.26;hy=-.07;hx=.48;hrx=.24;hry=.25;leglen=.27
    elif beagle:
        by=.11;brx=.57;bry=.27;hy=-.30;hx=.48;hrx=.21;hry=.23;leglen=.45
    elif cocker:
        by=.12;brx=.53;bry=.30;hy=-.32;hx=.45;hrx=.22;hry=.25;leglen=.44
    else:
        by=.02;brx=.61;bry=.25;hy=-.43;hx=.53;hrx=.20;hry=.23;leglen=.59
    # Background shadow under the animal.
    ground=by+bry+leglen
    sh=np.exp(-((x+.08)/.9)**2-((y-ground)/.07)**2)*.25
    im*=1-sh[:,:,None]
    def coat(kind):
        if cocker:
            co=np.broadcast_to(tan,(N,N,3)).copy()
            if v%8==6:
                ss=sig((curls+.2)/.16)
                co=co*(1-.7*ss[:,:,None])+black*.7*ss[:,:,None]
            return co
        if setter:
            co=np.broadcast_to(white,(N,N,3)).copy()
            co=co*(1-.70*spots[:,:,None])+spotcol*.70*spots[:,:,None]
            if kind=="body":
                patch=sig((1-((x+.25)/.27)**2-((y-by+.10)/.25)**2)/.12)
                if v%2: patch*=0
                co=co*(1-patch[:,:,None])+spotcol*patch[:,:,None]
            if kind=="ear": co=co*.22+spotcol*.78
            return co
        if kind=="body":
            # Black saddle, brown lower flank, and white breast/belly.
            co=np.broadcast_to(tan,(N,N,3)).copy()
            saddle=sig((.75-((x+.22)/.65)**2-((y-by+.13)/.35)**2)/.12)
            co=co*(1-saddle[:,:,None])+black*saddle[:,:,None]
            wh=sig((y-by-.10)/.055)*.9
            if basset:
                wh=np.maximum(wh,.8*sig((x-.17)/.08))
            return co*(1-wh[:,:,None])+white*wh[:,:,None]
        if kind=="leg" or kind=="chest" or kind=="muzzle":
            return np.broadcast_to(white,(N,N,3)).copy()
        return np.broadcast_to(tan,(N,N,3)).copy()
    def paint(mask,col,shapez=None,dark=1.0,ft=None):
        nonlocal im
        co=np.asarray(col)
        if co.ndim==1: co=np.broadcast_to(co,(N,N,3))
        if shapez is None: shade=np.ones((N,N))*.92
        else: shade=.64+.33*np.sqrt(np.clip(shapez,0,1))-.07*y
        shade*=dark
        texture=(.022*fur if not(cocker or setter) else .027*fur+.021*silk+.015*curls)
        if ft is not None: texture*=ft
        val=np.clip(co*shade[:,:,None]+texture[:,:,None],0,1)
        al=np.clip(mask,0,1)[:,:,None]
        im=im*(1-al)+val*al
    def ell(cx,cy,rx,ry,kind="body",angle=0,dark=1,custom=None,fuzzy=None):
        dx=x-cx;dy=y-cy
        u=dx*np.cos(angle)+dy*np.sin(angle)
        w=-dx*np.sin(angle)+dy*np.cos(angle)
        zz=1-(u/rx)**2-(w/ry)**2
        fuzz=(.055 if cocker else (.035 if setter else .009)) if fuzzy is None else fuzzy
        zz=zz+fuzz*fur
        mask=sig(zz/.025)
        paint(mask,coat(kind) if custom is None else custom,zz,dark)
    def segment(p,q,width,kind="leg",dark=1,custom=None):
        px,py=p;qx,qy=q
        t=np.clip(((x-px)*(qx-px)+(y-py)*(qy-py))/((qx-px)**2+(qy-py)**2),0,1)
        d=((x-(px+t*(qx-px)))**2+(y-(py+t*(qy-py)))**2)/(width*width)
        zz=1-d
        if cocker or setter: zz+=.055*fur
        paint(sig(zz/.04),coat(kind) if custom is None else custom,zz,dark)
    # Far legs first; joints and paws make a standing/walking silhouette.
    phase=.10*np.sin(v*1.31)
    for front in [False,True]:
        lx=.27 if front else -.48
        start=(lx,by+.10)
        knee=(lx+(.03 if front else -.07),by+bry+leglen*.44)
        foot=(lx+phase+(.07 if front else -.05),ground-.035)
        segment(start,knee,.067,"leg",.80)
        segment(knee,foot,.048,"leg",.80)
        ell(foot[0]+.035,foot[1],.10,.05,"leg",dark=.82)
    # Tail breed silhouette: raised hound tail; feathered spaniel/setter tail.
    if basset or beagle:
        pts=[(-brx+.02,by-.08),(-brx-.16,by-.25),(-brx-.22,by-.48)]
        segment(pts[0],pts[1],.050,"body")
        segment(pts[1],pts[2],.035,"leg")
    else:
        pts=[(-brx+.02,by-.10),(-brx-.20,by-.11),(-brx-.37,by+.01)]
        segment(pts[0],pts[1],.075 if setter else .07,"body")
        segment(pts[1],pts[2],.055,"body")
        if setter:
            for k in range(5):
                xx=-brx-.04-k*.05
                segment((xx,by-.08),(xx+.04,by+.12),.025,"body")
    ell(-.08,by,brx,bry,"body",angle=-.04)
    ell(.23,by-.02,.24,.34,"chest",angle=-.40)
    # Neck meets the skull with a smoothly shaded overlapping ellipsoid.
    neckcol=coat("head") if not setter else coat("body")
    ell(.34,(by+hy)/2,.21,.34,"head",angle=.42,custom=neckcol)
    # Near legs; muscular upper sections, slim lower sections, toes.
    for front in [False,True]:
        lx=.31 if front else -.47
        knee=(lx+(.0 if front else -.09),by+bry+leglen*.38)
        foot=(lx-phase+(.015 if front else .01),ground)
        ell(lx,by+.15,.13,.23,"body",angle=-.15 if front else .40)
        segment((lx,by+.19),knee,.075 if basset else .064,"leg")
        segment(knee,foot,.058 if basset else .048,"leg")
        ell(foot[0]+.045,foot[1],.11,.052,"leg")
        if cocker or setter:
            ell(knee[0]-.025,knee[1],.08,.19,"leg",angle=-.1)
    # Skull, white hound blaze, muzzle and nose.
    headcoat=coat("head")
    if basset or beagle:
        blaze=np.exp(-((x-hx-.04)/.045)**2)
        headcoat=headcoat*(1-.9*blaze[:,:,None])+white*.9*blaze[:,:,None]
    if setter:
        patch=sig((hx+.02-x)/.055)
        headcoat=headcoat*(1-.75*patch[:,:,None])+spotcol*.75*patch[:,:,None]
    ell(hx,hy,hrx,hry,"head",custom=headcoat,angle=-.18)
    mx=hx+(.23 if basset or setter else .19)
    my=hy+.105
    ell(mx,my,.22 if basset or setter else .18,.115 if not basset else .14,
        "muzzle",angle=.08,custom=tan*1.03 if cocker else None)
    # Slight jowls.
    ell(mx-.08,my+.08,.15,.10,"muzzle",custom=tan if cocker else None)
    # Hanging ears, with fur length characteristic of each breed.
    ecy=hy+(.22 if basset else (.10 if beagle else .20))
    erx=.13 if not cocker else .17
    ery=.36 if basset else (.24 if beagle else .33)
    earcol=coat("ear")*.80
    ell(hx-.12,ecy,erx,ery,"ear",angle=-.13,custom=earcol)
    # Fur folds on long ears.
    if cocker or setter:
        for k in range(5):
            e=hx-.22+k*.04
            m=np.exp(-((x-(e+.012*np.sin(y*35+k)))/.012)**2)
            m*=sig((y-hy+.03)/.03)*sig((hy+.47-y)/.04)*.12
            paint(m,earcol*.6)
    # Visible eye, brow, and basset lower lid.
    ex=hx+.095;ey=hy-.04
    if basset: ell(ex,ey+.016,.050,.029,"head",custom=np.array([.38,.18,.15]),fuzzy=0)
    ell(ex,ey,.042,.032 if cocker else .026,"head",custom=black*.65,fuzzy=0)
    ell(ex+.007,ey,.020,.023,"head",custom=np.array([.31,.20,.09]),fuzzy=0)
    ell(ex+.010,ey,.010,.019,"head",custom=black*.22,fuzzy=0)
    ell(ex-.009,ey-.010,.009,.008,"head",custom=white,fuzzy=0)
    nx=mx+(.18 if basset or setter else .15)
    ell(nx,my-.015,.060,.050,"head",custom=black*.6,fuzzy=0)
    ell(nx-.013,my-.033,.020,.012,"head",custom=np.array([.33,.33,.32]),fuzzy=0)
    # Muzzle seam.
    line=np.exp(-((y-my-.058)/.008)**2)*sig((x-mx+.06)/.012)*sig((mx+.15-x)/.012)
    paint(line*.55,black)
    if v%5==0:
        ell(mx+.04,my+.14,.045,.085,"muzzle",custom=np.array([.66,.36,.35]),fuzzy=0)
    # Natural variation in camera white balance, exposure and antialiasing.
    im=np.clip(im*r.uniform(.9,1.12)*r.uniform(.95,1.05,(1,1,3)),0,1)
    im=np.clip(im,0,1)**r.uniform(.9,1.1)
    im=gaussian_filter(im,(.45,.45,0))
    im=im.reshape(64,4,64,4,3).mean(axis=(1,3))
    im=np.clip(im+r.normal(0,.005,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_profiles.py").write_text(code)
ns={};exec(code,ns)
meta=[]
for batch in range(16):
    ims=[]
    for v in range(4*batch,4*batch+4):
        for j in [0,1,3,4]:
            ims.append(ns["render_profile"](j,v))
            meta.append((j,v))
    np.save(f"/work/dog_profiles_{batch:02d}.npy",np.stack(ims).reshape(16,-1))
np.save("/work/dog_profile_metadata.npy",np.array(meta))
print("Frozen 256 independent dog-profile probes in 16 batches.")
