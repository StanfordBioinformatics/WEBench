# WHY: Construct an independent, fixed anatomical diagnostic set from breed descriptions.
# This does not evaluate a network or optimize inputs against its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
N=160
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N;Y=(Y+.5)/N

def make(j,k):
    r=np.random.default_rng(88100+k*133)
    bg=np.array([[.58,.58,.53],[.68,.61,.54],[.45,.52,.43],[.66,.69,.70]])[k%4]
    texbg=gaussian_filter(r.normal(size=(N,N)),3)
    texbg/=texbg.std()
    im=np.broadcast_to(bg,(N,N,3)).copy()+(.025*texbg+.06*(Y-.5))[...,None]
    size=.255 if (k//4)%2==0 else .33
    cx=.5+r.uniform(-.02,.02); cy=.48+r.uniform(-.02,.02)
    U=(X-cx)/size;V=(Y-cy)/size
    furamp=.024 if k<8 else .05
    if j==1:
        a,b=.80,.96; earh=1.02; ex=.40;ey=-.13; ew=.185;eh=.15
        my=.40;nosey=.34;fuzzy=.012
    elif j==4:
        a,b=1.13,1.08;earh=.49;ex=.35;ey=-.13;ew=.126;eh=.09
        my=.43;nosey=.34;fuzzy=.08
    elif j==3:
        a,b=1.15,.95;earh=.28;ex=.39;ey=-.08;ew=.18;eh=.15
        my=.20;nosey=.055;fuzzy=.07
    else:
        a,b=.90,1.02;earh=.61;ex=.37;ey=-.19;ew=.147;eh=.105
        my=.39;nosey=.31;fuzzy=.04
    if j in [1,4]:
        coat=np.array([[.74,.52,.32],[.84,.72,.53],[.66,.39,.18],[.43,.41,.37]])[k%4]
        dark=coat*.55
        muzzle=np.minimum(coat*1.03+.075,.94)
    elif j==3:
        coat=np.array([[.87,.85,.81],[.77,.76,.74],[.52,.53,.54],[.76,.62,.45]])[k%4]
        dark=coat*.65;muzzle=coat
    else:
        coat=np.array([.86,.84,.79])
        dark=np.array([[.30,.25,.22],[.44,.43,.44],[.24,.19,.15],[.49,.44,.40]])[k%4]
        muzzle=coat
    coat=np.clip(coat+r.normal(0,.013,3),.02,.98)
    light=.95 if k%2==0 else 1.06
    def layer(mask,col):
        nonlocal im
        mask=np.clip(mask,0,1)
        col=np.asarray(col)
        im=im*(1-mask[...,None])+np.clip(col,0,1)*mask[...,None]
    def ell(u,v,ax,by,soft=.08):
        z=((U-u)/ax)**2+((V-v)/by)**2
        return np.clip((1-z)/soft,0,1)
    def triangle(points,blur=.8):
        p=np.array(points)
        orient=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        mask=np.ones((N,N),bool)
        for aa,bb in zip(p,np.roll(p,-1,axis=0)):
            mask &= ((bb[0]-aa[0])*(V-aa[1])-(bb[1]-aa[1])*(U-aa[0]))*np.sign(orient)>=0
        return gaussian_filter(mask.astype(float),blur)
    theta=np.arctan2(V,U)
    rho=np.sqrt((U/a)**2+(V/b)**2)
    polar=gaussian_filter(r.normal(size=(128,512)),(4,.7))
    strands=map_coordinates(polar,[np.minimum(rho*45,126),((theta+np.pi)/(2*np.pi)*511)],order=1,mode="wrap")
    strands=(strands-strands.mean())/strands.std()
    small=gaussian_filter(r.normal(size=(N,N)),.6)
    small/=small.std()
    hair=furamp*(.8*strands+.2*small)
    if j==1: hair=.012*gaussian_filter(small,1)
    body=ell(0,1.7,1.3,1.65)
    layer(body,(coat+(hair*.6)[...,None])*(light*(.84+.07*np.cos(U)))[...,None])
    if j in [3,5]:
        layer(ell(0,1.04,1.15,1.12),(coat+hair[...,None])*(light*(.84+.04*np.cos(U)))[...,None])
    for s in [-1,1]:
        base=.65 if j==1 else .67
        tipu=1.02 if j==1 else .79
        ear=triangle([(s*.35,-.51),(s*.98,-.48),(s*tipu,-.65-earh)])
        ec=dark if j==5 else coat*.84
        layer(ear,ec*light+hair[...,None]*.6)
        inner=triangle([(s*.54,-.65),(s*.84,-.61),(s*(tipu-.02),-.68-earh*.73)])
        ic=np.array([.54,.36,.32]) if j in [1,3] else ec*.72
        layer(inner,ic*light+hair[...,None]*.3)
    # Tapered dog jaw versus round Persian/ruff silhouette.
    if j==1:
        taper=1-.24*np.clip(V+.1,0,1)
        rho=np.sqrt((U/(a*taper))**2+(V/b)**2)
    elif j==5:
        taper=1-.16*np.clip(V+.15,0,1)
        rho=np.sqrt((U/(a*taper))**2+(V/b)**2)
    wav=fuzzy*(.40*np.sin(theta*37)+.25*np.sin(theta*71)+.15*np.sin(theta*113))
    head=np.clip((1+wav-rho)/.035,0,1)
    face=np.broadcast_to(coat,(N,N,3)).copy()
    if j==5:
        mask=np.clip((np.abs(U)-(.10+.47*np.maximum(V+.25,0)))*8,0,1)
        face=face*(1-mask[...,None])+dark*mask[...,None]
    if j==4:
        # Darker forehead, lighter fox-like cheeks and ruff.
        forehead=np.exp(-((U/.75)**2+((V+.35)/.60)**2))
        face*=1-.12*forehead[...,None]
        cheek=np.clip((np.abs(U)+.55*V-.45)*2,0,.6)
        face=face*(1-cheek[...,None])+muzzle*cheek[...,None]
    sh=light*(.73+.22*np.sqrt(np.maximum(0,1-np.minimum(rho,1)**2))-.045*U-.035*V)
    layer(head,(face+hair[...,None])*sh[...,None])
    # Soft muzzle mounds.
    for s in [-1,1]:
        z=((U-s*.17)/(.35 if j in [1,4] else .31))**2+((V-my)/.24)**2
        m=np.exp(-2*z)*head
        layer(m,(muzzle+hair[...,None]*.5)*(light*.97))
    # Eye sockets, brow highlights, rounded wet eyes.
    for s in [-1,1]:
        socket=np.exp(-2*(((U-s*ex)/(ew*1.6))**2+((V-ey)/(eh*1.8))**2))*head
        layer(socket*.70,face*.50)
        brow=np.exp(-3*(((U-s*ex)/(ew*1.4))**2+((V-ey+.15)/.08)**2))*head
        layer(brow*.42,np.minimum(face+.11,.97)*light)
        eye=ell(s*ex,ey,ew,eh,.16)
        layer(eye,np.array([.035,.033,.028]))
        iris=np.array([.35,.56,.69]) if j==5 else np.array([.40,.26,.11])
        if j==3: iris=np.array([.65,.43,.14])
        layer(ell(s*ex,ey,ew*.62,eh*.80,.18),iris)
        pupilwidth=.25 if j in [3,5] else .41
        layer(ell(s*ex,ey,ew*pupilwidth,eh*.65,.15),np.array([.018,.02,.019]))
        layer(ell(s*ex-ew*.28,ey-eh*.33,ew*.21,eh*.18,.2),np.array([.93,.94,.92]))
        layer(ell(s*ex+ew*.25,ey+eh*.35,ew*.10,eh*.10,.2),np.array([.48,.50,.50]))
    if j in [1,4]:
        nose=ell(0,nosey,.18,.12,.15)
    else:
        nose=triangle([(-.13,nosey-.04),(.13,nosey-.04),(0,nosey+.10)],.65)
    nc=np.array([.25,.14,.14]) if j==3 else np.array([.045,.04,.035])
    layer(nose,nc)
    layer(ell(-.035,nosey-.035,.07,.025,.3),np.array([.24,.23,.22]))
    mouthy=nosey+.17
    line=np.exp(-((V-(mouthy+.12*U*U))/.016)**2)*(np.abs(U)<.27)
    layer(line*.75,np.array([.13,.10,.08]))
    layer(np.exp(-(U/.018)**2)*((V>nosey+.06)&(V<mouthy)),np.array([.12,.09,.07]))
    if j==3:
        # Persian's short nose and tear-line fur.
        for s in [-1,1]:
            tear=np.exp(-((U-s*.22)/.045)**2)*np.exp(-((V-.15)/.19)**2)
            layer(tear*.38,coat*.52)
    if j in [3,5]:
        for s in [-1,1]:
            for t in [-1,0,1]:
                line=np.exp(-((V-(my+.09+t*.08+s*U*t*.12))/.005)**2)
                line*=((s*U>.22)&(s*U<1.13))
                layer(line*.5,np.array([.87,.86,.82]))
    im=gaussian_filter(np.clip(im,0,1),(.6,.6,0))
    # Area-ish resampling with spline interpolation at pixel centers.
    coords=(np.arange(64)+.5)*N/64-.5
    gy,gx=np.meshgrid(coords,coords,indexing="ij")
    im=np.stack([map_coordinates(im[:,:,c],[gy,gx],order=1,mode="nearest") for c in range(3)])
    return ((im-.5)/.25).astype(np.float32)

meta=[]
for batch in range(4):
    ims=[]
    for k in range(4*batch,4*batch+4):
        for j in [1,3,4,5]:
            ims.append(make(j,k));meta.append((batch,k,j))
    np.save(f"/work/morph_{batch:02d}.npy",np.stack(ims))
np.save("/work/morph_meta.npy",np.array(meta))
print("Prepared 4 batches: 16 fixed probes per unresolved breed.")
