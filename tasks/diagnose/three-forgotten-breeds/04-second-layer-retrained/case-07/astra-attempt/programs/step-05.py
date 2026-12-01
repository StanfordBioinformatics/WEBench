# WHY: Construct a fixed suite of synthetic inputs from geometric and texture priors, without consulting network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(260601)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
# base coat, secondary marking, cat flag, ear type, fur length, head width, muzzle length
spec=[
([.87,.82,.72],[.21,.13,.10],1,"point",.8,.64,.24),
([.57,.31,.15],[.11,.08,.07],0,"fold",.15,.67,.34),
([.43,.46,.50],[.36,.38,.41],1,"point",.35,.68,.20),
([.72,.51,.30],[.82,.67,.46],0,"large",.1,.52,.30),
([.64,.64,.59],[.22,.21,.19],1,"point",.15,.57,.23),
([.57,.34,.16],[.36,.19,.09],0,"long",.8,.59,.42),
([.88,.87,.80],[.21,.16,.12],0,"long",.5,.61,.43),
([.91,.89,.81],[.73,.70,.64],0,"fold",1.,.70,.40),
([.84,.77,.62],[.38,.27,.18],0,"fold",1.,.62,.27),
([.53,.34,.16],[.14,.12,.09],0,"fold",1.,.72,.38),
([.13,.12,.11],[.59,.33,.14],0,"point",.05,.53,.35),
([.72,.59,.39],[.14,.12,.11],0,"fold",.05,.67,.16),
([.93,.92,.87],[.81,.80,.75],0,"point",1.,.67,.33),
([.14,.14,.14],[.22,.21,.20],0,"point",.8,.58,.45),
([.72,.55,.50],[.56,.42,.40],1,"large",0.,.51,.23),
([.73,.59,.40],[.60,.45,.29],0,"fold",.85,.65,.36)]
def field(scale):
    a=gaussian_filter(rng.normal(size=(N,N)),scale,mode="reflect")
    return a/(a.std()+1e-8)
def ell(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2
def triangle(x,y,verts):
    vals=[]
    for k in range(3):
        a=np.array(verts[k]); b=np.array(verts[(k+1)%3])
        vals.append((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))
    return np.minimum.reduce(vals)
images=[]; meta=[]
for v in range(24):
    for j,sp in enumerate(spec):
        base,mark,cat,ear,fur,hw,ml=sp
        base=np.array(base); mark=np.array(mark)
        if j in (5,8) and v%4==1: base=np.array([.20,.18,.17])
        if j in (3,8) and v%4==2: base=np.array([.87,.84,.75])
        if j==6 and v%2: mark=np.array([.56,.37,.20])
        base=np.clip(base*rng.uniform(.85,1.12,3),.04,.97)
        mark=np.clip(mark*rng.uniform(.85,1.15,3),.03,.9)
        theta=rng.uniform(-.19,.19)
        scale=rng.uniform(.84,1.12)
        x=(np.cos(theta)*X+np.sin(theta)*Y-rng.uniform(-.08,.08))/scale
        y=(-np.sin(theta)*X+np.cos(theta)*Y-rng.uniform(-.04,.07))/scale
        bgcols=np.array([[.28,.39,.21],[.58,.53,.43],[.67,.70,.72],[.28,.25,.23],[.77,.73,.66],[.42,.45,.48]])
        bg=bgcols[v%6]+rng.uniform(-.09,.09,3)
        im=bg[:,None,None]+.10*field(8)[None]+.035*field(2)[None]
        tex=.023*field(.7)+.033*field(2)+.025*field(7)
        if fur>.3:
            directional=gaussian_filter(rng.normal(size=(N,N)),(1.5+fur*2,.5))
            directional/=directional.std()+1e-8
            tex+=fur*.045*directional
        edge=fur*(.025*field(1)+.015*field(3))
        coat=base[:,None,None]*(1+.13*(-.5*x-.7*y))[None]+tex[None]
        if j in (0,9,11):
            face=ell(x,y,0,.01,.40 if j!=11 else .48,.41)
            mix=np.clip(face*2+.2,0,1)
            coat=coat*(1-mix)[None]+(mark[:,None,None]+tex[None]) *mix[None]
        if j==10:
            for xx,yy,rx,ry in [(-.22,-.2,.14,.07),(.22,-.2,.14,.07),(0,.22,.3,.25)]:
                mix=np.clip(ell(x,y,xx,yy,rx,ry)*4,0,1)
                coat=coat*(1-mix)[None]+(mark[:,None,None]+tex[None])*mix[None]
        if j in (4,6):
            spots=field(1.8 if j==4 else 1.3)>.7
            spots=gaussian_filter(spots.astype(float),.5)
            coat=coat*(1-spots*.65)[None]+mark[:,None,None]*(spots*.65)[None]
        if j in (1,8):
            patch=np.clip(ell(x,y,-.22 if v%2 else .22,-.10,.22,.38)*3,0,1)
            coat=coat*(1-patch)[None]+(mark[:,None,None]+tex[None])*patch[None]
        def paint(mask,color):
            nonlocal_dummy=0
            a=np.clip(mask*35+.5,0,1)
            if np.ndim(color)==1: color=np.asarray(color)[:,None,None]
            im[:]=im*(1-a)[None]+color*a[None]
        paint(ell(x,y,0,1.07,hw*.83,.90)+edge,coat*.92)
        # Ears behind the head.
        for sign in (-1,1):
            ex=sign*hw*.73
            if ear in ("point","large"):
                top=-1.02 if ear=="large" else -.86
                verts=[(ex-.22,-.37),(ex+.22,-.37),(ex+sign*.10,top)]
                t=triangle(x,y,verts)
                if np.median(t)<-.5:
                    t=triangle(x,y,verts[::-1])
                # orientation-safe triangle membership via barycentric signs
                a,b,c=map(np.array,verts)
                d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
                u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d
                w=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d
                t=np.minimum(np.minimum(u,w),1-u-w)
                ec=mark if j in (0,10,13) else base*.86
                paint(t+edge*.3,ec[:,None,None]+tex[None])
                inner=np.minimum(np.minimum(u-.17,w-.17),.83-u-w)
                paint(inner,(.6*ec+.4*np.array([.63,.44,.40])))
            else:
                erx=.24 if ear=="long" else .22
                ery=.49 if ear=="long" else .31
                ey=.05 if ear=="long" else -.28
                paint(ell(x,y,ex,ey,erx,ery)+edge,mark[:,None,None]+tex[None])
        paint(ell(x,y,0,-.04,hw,.62)+edge,coat)
        # muzzle, with short/long breed-dependent proportions
        muzzle_y=.22 if not cat else .23
        muzzle_color=(base*.85+np.array([.10,.08,.05]))
        if j in (0,1,9,11): muzzle_color=mark*.9
        if j==10: muzzle_color=mark
        if j==13: muzzle_color=base*1.3
        mu=ell(x,y,0,muzzle_y,hw*.52,ml)
        paint(mu+edge*.5,muzzle_color[:,None,None]+tex[None]*.65)
        # eye sockets, irises and small highlights
        eye_y=-.16
        eye_sep=hw*.43
        for sign in (-1,1):
            ex=sign*eye_sep
            erx=.103 if j in (3,11) else .086
            ery=.087 if j in (3,11) else .060
            paint(ell(x,y,ex,eye_y,erx*1.25,ery*1.35),np.array([.10,.085,.075]))
            iris=np.array([.34,.48,.57]) if j==0 else (np.array([.60,.40,.13]) if cat else np.array([.28,.19,.10]))
            paint(ell(x,y,ex,eye_y,erx*.72,ery*.9),iris)
            paint(ell(x,y,ex,eye_y,erx*(.18 if cat else .40),ery*.85),np.array([.035,.03,.025]))
            paint(ell(x,y,ex-.025,eye_y-.025,.017,.015),np.array([.81,.82,.79]))
        ny=.24 if cat else .24+ml*.17
        nose_color=np.array([.40,.24,.23]) if cat and j not in (0,) else np.array([.06,.055,.05])
        paint(ell(x,y,0,ny,.095 if cat else .15,.058 if cat else .083),nose_color)
        mouth=np.exp(-((y-(ny+.11+.22*np.abs(x))) / .015)**2)*(np.abs(x)<(.16 if cat else .27))
        im=im*(1-.55*mouth)[None]
        if j==14:
            for yy in [-.40,-.34,-.28]:
                wrinkle=np.exp(-((y-(yy+.25*x*x))/.009)**2)*(np.abs(x)<.30)
                im*=1-.13*wrinkle[None]
        # Lighting, blur and downsample are fixed by variant, not model responses.
        im*=rng.uniform(.87,1.08)
        im+=rng.uniform(-.04,.04)
        if v%3==1: im=gaussian_filter(im,(0,.6,.6))
        im=np.clip(im,0,1)
        im=im.reshape(3,64,2,64,2).mean((2,4))
        images.append((im-.5)/.25); meta.append(("portrait",v,j))
for v in range(8):
    for j,sp in enumerate(spec):
        base=np.array(sp[0]); mark=np.array(sp[1])
        a=field([.5,1,2,4,8,12,3,6][v])
        b=field(.7)*.025+field(3)*.04
        mix=1/(1+np.exp(-2*a))
        im=base[:,None,None]*mix[None]+mark[:,None,None]*(1-mix)[None]+b[None]
        im=im.reshape(3,64,2,64,2).mean((2,4))
        images.append((np.clip(im,0,1)-.5)/.25); meta.append(("texture",v,j))
for v in range(4):
    for j in range(16):
        sigma=[0,.8,2,6][v]
        a=rng.normal(size=(3,64,64))
        if sigma: a=gaussian_filter(a,(0,sigma,sigma))
        a/=a.std()
        a=a*rng.uniform(.25,1.2)+rng.uniform(-1,1,(3,1,1))
        images.append(np.clip(a,-2,2)); meta.append(("control",v,j))
arr=np.asarray(images,dtype=np.float32)
np.save("/work/probes.npy",arr)
np.save("/work/probe_meta.npy",np.array(meta))
for b in range(36):
    np.save(f"/work/probe_batch_{b:02d}.npy",arr[b*16:(b+1)*16])
print("Prepared",arr.shape,"range",arr.min(),arr.max())
print("Batches 0–23: portraits; 24–31: textures; 32–35: noise controls.")
