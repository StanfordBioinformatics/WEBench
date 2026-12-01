# WHY: Generate predetermined breed-inspired illustrations from geometric shapes and procedural fur.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
rng=np.random.default_rng(7202026)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
cats={0,3,7,8,10,11,12,13}
basecols=np.array([
 [.57,.35,.18],[.73,.43,.20],[.57,.34,.17],[.55,.57,.54],
 [.65,.40,.19],[.91,.89,.82],[.91,.89,.83],[.45,.39,.29],
 [.85,.80,.69],[.73,.61,.41],[.87,.85,.78],[.40,.45,.48],
 [.81,.75,.61],[.69,.56,.52],[.77,.65,.45],[.65,.44,.23]])
bank=[]
def noise(sig):
    f=gaussian_filter(rng.normal(size=(64,64)),sig)
    return (f-f.mean())/(f.std()+1e-8)
for variant in range(24):
  for breed in range(16):
    iscat=breed in cats
    zoom=[1.,.80,1.16][variant%3]
    angle=rng.uniform(-.13,.13)
    ox,oy=rng.uniform(-.09,.09,2)
    x=((X-ox)*np.cos(angle)+(Y-oy)*np.sin(angle))/zoom
    y=(-(X-ox)*np.sin(angle)+(Y-oy)*np.cos(angle))/zoom+.03
    coarse=noise(7); mid=noise(1.5); fine=noise(.4)
    fur=.017*fine+.025*mid+.018*coarse
    bgcol=np.array([[.37,.45,.26],[.59,.55,.48],[.29,.31,.32],
                    [.74,.72,.65],[.35,.43,.45],[.51,.36,.25]])[variant%6]
    image=bgcol[None,None,:]+.055*noise(4)[...,None]+.015*noise(.8)[...,None]
    col=basecols[breed]*rng.uniform(.90,1.08)+rng.uniform(-.025,.025,3)
    if breed==8 and variant%4==1: col=np.array([.55,.52,.48])
    if breed==8 and variant%4==2: col=np.array([.76,.48,.24])
    if breed==7 and variant%4==1: col=np.array([.60,.59,.54])
    if breed==13 and variant%4==1: col=np.array([.45,.45,.44])
    if breed==4 and variant%4==2: col=np.array([.18,.14,.11])
    light=.91-.14*x-.09*y
    def ell(cx,cy,rx,ry,rough=0.,slope=70.):
        d=((x-cx)/rx)**2+((y-cy)/ry)**2
        return 1/(1+np.exp(np.clip(slope*(d-1+rough*mid),-60,60)))
    def tri(ax,ay,bx,by,cx,cy,soft=.014):
        v=[]
        for px,py,qx,qy in [(ax,ay,bx,by),(bx,by,cx,cy),(cx,cy,ax,ay)]:
            v.append(((x-px)*(qy-py)-(y-py)*(qx-px))/np.hypot(qx-px,qy-py))
        a=np.stack(v)
        d=np.maximum(np.min(a,0),np.min(-a,0))
        return 1/(1+np.exp(np.clip(-d/soft,-60,60)))
    def paint(mask,color,text=.7,shading=True):
        nonlocal_dummy=None
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(64,64,3)).copy()
        c=c*(light[...,None] if shading else 1)+text*fur[...,None]
        image[:]=image*(1-mask[...,None])+c*mask[...,None]
    long=breed in {4,5,6,7,8,10,14,15}
    rough=.05 if long else .015
    # Chest and neck.
    paint(ell(0,.89,.62,.70,rough),col)
    if breed in {1,2,5,6,7,10,12}:
        paint(ell(0,.86,.31,.59,rough),np.minimum(col+.15,1))
    # Ears.
    earcol=col*.79
    if breed in {9,12,10}: earcol=np.array([.18,.15,.12]) if breed!=10 else np.array([.32,.34,.35])
    if breed==6: earcol=np.array([.09,.09,.08])
    if iscat or breed==15:
        eh=.90 if breed in {0,12,13} else .77
        if breed==13: eh=1.03
        for side in [-1,1]:
            ear=tri(side*.16,-.43,side*.59,-eh,side*.61,-.15)
            paint(ear,earcol,.5)
            inner=tri(side*.28,-.44,side*.56,-eh+.12,side*.51,-.23)
            paint(inner,earcol*.62+np.array([.14,.075,.07]),.15)
    else:
        for side in [-1,1]:
            if breed==9:
                paint(tri(side*.35,-.46,side*.75,-.43,side*.58,-.02),earcol)
            else:
                erx=.23 if breed not in {4,6,14} else .28
                ery=.53 if breed in {1,4} else .42
                paint(ell(side*.55,-.02,erx,ery,rough),earcol)
    # Head; rounder for flat-faced breeds, elongated for terriers.
    hx=.51 if iscat else .51
    hy=.53 if iscat else .57
    if breed in {8,9,6}: hx=.57; hy=.49
    if breed in {0,12,13}: hx=.47; hy=.55
    if breed in {14,15}: hx=.48; hy=.59
    head=ell(0,-.02,hx,hy,rough)
    paint(head,col)
    # Coat markings.
    if breed in {3,7}:
        pattern=np.sin(21*x+2.2*np.sin(9*y)+.7*coarse)
        stripes=np.clip((pattern-.25)*1.4,0,1)*head
        if breed==3:
            stripes*=np.clip((np.sin(23*y+mid)-.0)*1.5,0,1)
        paint(.56*stripes,col*.48,.3)
        for s in [-1,1]:
            mark=np.exp(-((x-s*(.12+.18*(y+.5))) /.025)**2)*np.exp(-((y+.38)/.18)**2)
            paint(mark*head,col*.35,.2)
    if breed==1:
        paint(ell(0,-.10,.15,.49)*head,np.array([.94,.91,.82]))
        paint(ell(0,.33,.37,.28)*head,np.array([.93,.90,.82]))
    if breed==2:
        paint(ell(0,.30,.36,.27)*head,np.array([.14,.12,.10]))
        if variant%2==0: paint(ell(.02,.17,.095,.42)*head,np.array([.90,.87,.79]))
    if breed==6:
        for s in [-1,1]:
            paint(ell(s*.35,-.10,.28,.35)*head,np.array([.08,.08,.07]))
        paint(ell(0,-.19,.13,.39)*head,np.array([.97,.94,.87]))
    if breed in {9,10,12}:
        mc=np.array([.14,.12,.10]) if breed in {9,12} else np.array([.35,.37,.38])
        paint(ell(0,.22 if breed==9 else .05,.42 if breed==9 else .39,
                  .29 if breed==9 else .40)*head,mc,.45)
        if breed==10 and variant%2:
            paint(tri(0,-.25,-.25,.42,.25,.42)*head,np.array([.92,.90,.83]))
    if breed==15:
        for s in [-1,1]:
            paint(ell(s*.45,.12,.16,.45)*head,np.array([.28,.29,.29]))
        paint(ell(0,-.38,.23,.16)*head,np.array([.40,.37,.31]))
    # Shaggy hair highlights, radiating along the cheeks.
    if long:
        rad=np.sqrt(x*x+(y+.10)**2)+.1
        theta=np.arctan2(y+.10,x)
        hair=np.sin(theta*100+rad*11+mid)*.018
        image[:]+=hair[...,None]*head[...,None]
    # Muzzle cheeks.
    ny=.24 if iscat else .30
    if breed in {8,6,9}: ny=.14
    muzzlecol=np.minimum(col*1.10+.08, .97)
    if breed in {9,2}: muzzlecol=np.array([.18,.16,.13])
    if breed==12: muzzlecol=np.array([.24,.20,.16])
    if breed==10: muzzlecol=np.array([.60,.61,.59])
    if breed in {1,6}: muzzlecol=np.array([.93,.90,.83])
    mx=.15 if iscat else .20
    for s in [-1,1]:
        paint(ell(s*.13,ny+.055,mx,.12 if iscat else .16,rough),muzzlecol)
    # Eyes, with dark rims, coloured irises and a small specular highlight.
    ey=-.16 if breed not in {6,8,9} else -.12
    ex=.235 if breed not in {6,8,9} else .27
    for s in [-1,1]:
        rx=.100 if iscat else .092
        ry=.064 if iscat else .069
        if breed in {6,8,9}: rx=.108; ry=.090
        paint(ell(s*ex,ey,rx*1.2,ry*1.25),np.array([.055,.047,.037]),.1)
        iris=np.array([.53,.58,.25]) if iscat else np.array([.22,.14,.075])
        if breed in {10,12}: iris=np.array([.28,.51,.65])
        if breed==0: iris=np.array([.57,.47,.17])
        paint(ell(s*ex,ey,rx*.85,ry*.84),iris,.05,False)
        paint(ell(s*ex,ey,rx*(.18 if iscat else .47),ry*.82),np.array([.018,.019,.016]),0,False)
        paint(ell(s*ex-.022,ey-.022,.015,.015),np.array([.88,.88,.82]),0,False)
        brow=np.exp(-((y-(ey-.11+s*.08*(x-s*ex)))/.019)**2)*np.exp(-((x-s*ex)/.13)**2)
        paint(.42*brow*head,col*.62,.1)
    # Nose and mouth.
    if iscat:
        nc=np.array([.30,.18,.17]) if breed not in {11,12} else np.array([.16,.14,.14])
        paint(tri(-.080,ny-.025,.080,ny-.025,0,ny+.055),nc,.05)
    else:
        paint(ell(0,ny,.115,.072),np.array([.055,.048,.040]),.1)
        paint(ell(-.035,ny-.025,.040,.014),np.array([.19,.18,.17]),0,False)
        for s in [-1,1]: paint(ell(s*.060,ny+.005,.020,.018),np.array([.015,.012,.010]),0,False)
    line=np.exp(-(x/.012)**2)*np.exp(-((y-ny-.085)/.065)**2)
    paint(.65*line,np.array([.12,.10,.09]),0)
    mouth=np.exp(-((y-(ny+.15-.35*np.abs(x)))/.012)**2)*np.exp(-(x/.22)**4)
    paint(.45*mouth,np.array([.18,.14,.12]),0)
    # Forehead wrinkles for short-coated flat-faced and hairless breeds.
    if breed in {2,9,13}:
        for t in [0,1,2]:
            line=np.exp(-((y-(-.31-t*.065+.13*np.cos(5*x)))/.012)**2)*np.exp(-(x/.33)**4)
            paint(.15*line*head,col*.48,0)
    # Fine whiskers for cats.
    if iscat:
        for s in [-1,1]:
            for t in [-1,0,1]:
                line=np.exp(-((y-(ny+.09+t*.055+s*.17*t*x))/.006)**2)
                region=(s*x>.17)&(s*x<.69)
                paint(.28*line*region,np.array([.77,.76,.70]),0,False)
    # Fixed variation in illumination, focus and sensor-like noise.
    image*=rng.uniform(.86,1.08)
    image+=rng.normal(0,.006,size=image.shape)
    blur=[.28,.45,.68,.90][(variant//3)%4]
    image=gaussian_filter(image,(blur,blur,0))
    image=np.clip(image,0,1)
    bank.append(((image.transpose(2,0,1)-.5)/.25).astype(np.float32))
bank=np.stack(bank)
np.save("/work/portraits.npy",bank)
for b in range(24): np.save(f"/work/probes/portrait_{b:02}.npy",bank[16*b:16*(b+1)])
print("Saved",bank.shape,"fixed portraits, one of each breed per block.")
