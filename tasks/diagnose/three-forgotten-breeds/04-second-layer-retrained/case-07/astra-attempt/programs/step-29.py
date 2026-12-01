# WHY: Build a second fixed, all-class synthetic diagnostic family from breed appearance priors, without using logits or fitting inputs.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(419327)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
spec=[
([.88,.84,.75],[.22,.15,.11],1,"point",.9,.65),
([.59,.33,.17],[.12,.09,.07],0,"fold",.1,.77),
([.45,.48,.51],[.38,.41,.44],1,"point",.3,.72),
([.75,.56,.34],[.83,.70,.50],0,"large",.05,.50),
([.67,.65,.59],[.22,.20,.17],1,"point",.15,.60),
([.57,.34,.17],[.41,.24,.12],0,"long",.8,.63),
([.91,.89,.83],[.19,.16,.13],0,"long",.65,.75),
([.92,.90,.83],[.80,.77,.70],0,"fold",1.,.86),
([.83,.76,.62],[.36,.25,.18],0,"fold",1.,.56),
([.58,.39,.20],[.12,.10,.08],0,"fold",1.,.90),
([.11,.11,.10],[.62,.36,.17],0,"point",.05,.56),
([.73,.60,.41],[.13,.11,.09],0,"fold",.05,.60),
([.94,.92,.87],[.84,.82,.75],0,"point",1.,.78),
([.12,.12,.12],[.20,.20,.19],0,"point",.9,.57),
([.73,.56,.51],[.58,.43,.40],1,"large",0.,.55),
([.75,.60,.40],[.65,.50,.32],0,"fold",.95,.65)]
def field(s):
    a=gaussian_filter(rng.normal(size=(N,N)),s)
    return a/(a.std()+1e-8)
def ell(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2
def tri(x,y,verts):
    a,b,c=map(np.array,verts)
    d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
    u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d
    v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d
    return np.minimum.reduce([u,v,1-u-v])
images=[]
for v in range(14):
    for j,(base,mark,cat,ear,fur,size) in enumerate(spec):
        base=np.array(base)*rng.uniform(.88,1.10,3); mark=np.array(mark)
        if j in [5,8] and v%4==1: base=np.array([.22,.20,.18])
        if j==5 and v%4==2: base=np.array([.79,.63,.40])
        if j==6 and v%2: mark=np.array([.54,.34,.18])
        # Fixed alternation of full-body and closer three-quarter crops.
        scale=1.0 if v<7 else 1.6
        dx=0 if v<7 else -.18
        dy=0 if v<7 else .14
        th=rng.uniform(-.08,.08)
        x=(np.cos(th)*X+np.sin(th)*Y)/scale+dx
        y=(-np.sin(th)*X+np.cos(th)*Y)/scale+dy
        if v%2: x=-x
        # All geometry below is expressed before horizontal reflection.
        sky=np.array([.54,.61,.63]) if v%3==0 else np.array([.35,.40,.27])
        ground=np.array([.43,.40,.29]) if v%3==1 else np.array([.33,.42,.23])
        mix=np.clip((Y+.2)*2,0,1)
        im=sky[:,None,None]*(1-mix)[None]+ground[:,None,None]*mix[None]
        im+=.07*field(9)[None]+.03*field(3)[None]
        tex=.025*field(.6)+.03*field(2)+fur*.04*field(1)
        directional=gaussian_filter(rng.normal(size=(N,N)),(2.0,.4))
        tex+=fur*.025*directional/(directional.std()+1e-8)
        edge=fur*(.021*field(.7)+.012*field(2))
        coat=base[:,None,None]*(1-.10*y+.07*x)[None]+tex[None]
        if j in [4,6]:
            spots=gaussian_filter((field(1.6 if j==4 else .9)>.65).astype(float),.4)
            coat=coat*(1-spots*.72)[None]+mark[:,None,None]*(spots*.72)[None]
        if j==8:
            patch=np.clip(ell(x,y,-.28,.1,.25,.28)*3,0,1)
            coat=coat*(1-patch)[None]+mark[:,None,None]*patch[None]
        def paint(m,c,soft=45):
            a=np.clip(m*soft+.5,0,1)
            c=np.asarray(c)
            if c.ndim==1: c=c[:,None,None]
            im[:]=im*(1-a)[None]+c*a[None]
        # Distant legs, body, then foreground legs.
        leglen=.43 if j not in [3,8,11,13] else .32
        by=.12
        for lx in [-.45,.17]:
            paint(ell(x,y,lx+.07,by+leglen*.65,.075,leglen*.68)+edge*.5,coat*.77)
        paint(ell(x,y,-.19,by,.56,.28+(fur*.025))+edge,coat)
        for lx in [-.49,.12]:
            leg=ell(x,y,lx,by+leglen*.65,.09 if not cat else .065,leglen*.69)
            paint(leg+edge*.6,coat)
            if j in [0,10]:
                paint(ell(x,y,lx,by+leglen*1.16,.11,.085),mark[:,None,None]+tex[None])
        # Tail and chest.
        tail=ell(x,y,-.76,-.02,.17,.095)
        paint(tail+edge,coat)
        neckw=.22 if cat else (.29 if j in [7,9,12] else .23)
        paint(ell(x,y,.25,-.07,neckw,.33)+edge*1.4,coat)
        if j in [1,6]:
            paint(ell(x,y,.27,.13,.13,.20),np.array([.85,.83,.76])[:,None,None]+tex[None])
        if j==9:
            # Broad tawny mane, not a changed class score target.
            paint(ell(x,y,.24,-.19,.31,.36)+edge*1.4,coat*.92)
        hx=.39; hy=-.30
        hw=.20 if cat else (.23 if j in [1,7,9,11] else .19)
        hh=.24 if cat else .23
        # Rear ear.
        if ear in ["point","large"]:
            top=hy-(.42 if ear=="large" else .34)
            paint(tri(x,y,[(hx-.17,hy-.08),(hx+.02,hy-.08),(hx-.07,top)])+edge*.4,
                  (mark if j in [0,10,13] else base*.9)[:,None,None]+tex[None])
        else:
            paint(ell(x,y,hx-.14,hy+.04,.12,.29 if ear=="long" else .16)+edge,mark[:,None,None]+tex[None])
        face=coat.copy()
        if j in [0,1,9,11]:
            mask=np.clip(ell(x,y,hx+.07,hy+.02,hw*.88,hh*.85)*3,0,1)
            face=face*(1-mask)[None]+(mark[:,None,None]+tex[None]) *mask[None]
        paint(ell(x,y,hx,hy,hw,hh)+edge*.7,face)
        if ear in ["point","large"]:
            top=hy-(.40 if ear=="large" else .31)
            t=tri(x,y,[(hx-.10,hy-.10),(hx+.08,hy-.10),(hx+.015,top)])
            paint(t+edge*.3,(mark if j in [0,10,13] else base*.88)[:,None,None]+tex[None])
        # Muzzle points right in canonical coordinates.
        ml=.08 if cat or j==11 else (.19 if j in [5,6,7,9,13] else .13)
        mc=mark if j in [0,1,9,10,11] else base*.95
        paint(ell(x,y,hx+hw*.75,hy+.07,ml+.06,.085+fur*.025)+edge*.6,mc[:,None,None]+tex[None])
        nx=hx+hw*.75+ml*.86
        paint(ell(x,y,nx,hy+.055,.045,.035),np.array([.06,.055,.05]))
        ex=hx+.085; ey=hy-.035
        paint(ell(x,y,ex,ey,.052,.035),np.array([.06,.055,.045]))
        iris=np.array([.41,.56,.63]) if j==0 else (np.array([.64,.43,.14]) if cat else np.array([.28,.19,.10]))
        paint(ell(x,y,ex+.004,ey,.032,.025),iris)
        paint(ell(x,y,ex+.01,ey,.012,.023),np.array([.025,.025,.02]))
        paint(ell(x,y,ex-.008,ey-.01,.009,.007),np.array([.85,.85,.82]))
        if j==10:
            paint(ell(x,y,ex-.01,ey-.055,.056,.019),mark)
        if j==14:
            wrinkles=np.exp(-((y-(hy-.12+.6*(x-hx)**2))/.009)**2)*(np.abs(x-hx)<.17)
            im*=1-.15*wrinkles[None]
        im*=rng.uniform(.85,1.1)
        im=gaussian_filter(im,(0,.35+.15*(v%3),.35+.15*(v%3)))
        im=np.clip(im,0,1).reshape(3,64,2,64,2).mean((2,4))
        images.append((im-.5)/.25)
a=np.asarray(images,dtype=np.float32)
np.save("/work/profiles.npy",a)
for v in range(14): np.save(f"/work/profile_batch_{v:02d}.npy",a[v*16:(v+1)*16])
print("Prepared fixed profile suite:",a.shape,"range",a.min(),a.max())
