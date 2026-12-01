# WHY: Construct a fixed procedural probe set from stated breed morphology, without using network behavior.
import numpy as np, json
from scipy.ndimage import gaussian_filter, rotate
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, rotate

N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def smooth(a,s=1):
    return gaussian_filter(a,s)
def sig(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))
def render(j,k):
    rng=np.random.default_rng(710003+1009*j+7919*k)
    bgtype=k%4
    colors=[([.30,.39,.20],[.56,.58,.36]),
            ([.44,.35,.27],[.76,.69,.57]),
            ([.40,.43,.45],[.76,.76,.72]),
            ([.24,.28,.27],[.56,.57,.51])]
    c0,c1=map(np.array,colors[bgtype])
    noise=smooth(rng.normal(size=(N,N)),8)
    noise/=noise.std()
    mix=np.clip(.5+.16*noise+.14*yy,0,1)
    im=c0[None,None,:]*(1-mix[...,None])+c1[None,None,:]*mix[...,None]
    im+=smooth(rng.normal(size=(N,N)),.65)[...,None]*.025
    # A common pose/lighting schedule, fixed independently of the weights.
    portrait=(k%3!=0)
    scale=rng.uniform(.82,1.12) if portrait else rng.uniform(.60,.82)
    dx=rng.uniform(-.10,.10); dy=rng.uniform(-.05,.12) if portrait else -.14
    ang=rng.uniform(-.13,.13)
    X=((xx-dx)*np.cos(ang)+(yy-dy)*np.sin(ang))/scale
    Y=(-(xx-dx)*np.sin(ang)+(yy-dy)*np.cos(ang))/scale
    depth=np.full((N,N),-100.)
    fine=rng.normal(size=(N,N))
    fur=smooth(fine,(1.2,.4))
    fur/=fur.std()
    coarse=smooth(rng.normal(size=(N,N)),3)
    coarse/=coarse.std()
    spots=smooth(rng.normal(size=(N,N)),rng.uniform(.65,1.35))
    spots/=spots.std()
    white=np.array([.87,.85,.79])
    black=np.array([.075,.064,.057])
    tan=np.array([.54,.31,.15])
    dark=np.array([.19,.12,.085])
    cream=np.array([.78,.72,.60])
    grey=np.array([.43,.44,.43])
    if j in [2,6,7]:
        if k%4==0: dark=np.array([.30,.28,.27])
        elif k%4==1: dark=np.array([.23,.20,.18])
        cream += rng.uniform(-.06,.07)
    def ellipse(cx,cy,rx,ry,z,rz,color,coat=None,fluff=.0,roll=0.,gloss=0.):
        nonlocal im,depth
        a=(X-cx)*np.cos(roll)+(Y-cy)*np.sin(roll)
        b=-(X-cx)*np.sin(roll)+(Y-cy)*np.cos(roll)
        u=a/rx; v=b/ry
        rad=u*u+v*v
        boundary=1+fluff*(.035*fur+.018*coarse)
        inside=rad<boundary
        zz=np.sqrt(np.maximum(1-rad,0))
        zsurf=z+rz*zz
        mask=inside & (zsurf>depth)
        col=np.broadcast_to(np.asarray(color),(N,N,3)).copy()
        if coat is not None: col=coat(u,v,zz,col)
        normalx=u/rx; normaly=v/ry; normalz=zz/rz
        norm=np.sqrt(normalx**2+normaly**2+normalz**2)+1e-8
        light=np.maximum(0,(-.35*normalx-.45*normaly+.82*normalz)/norm)
        shade=.66+.34*light
        grain=(.025+.024*fluff)*fur+.017*coarse
        col=col*(shade+grain)[...,None]
        if gloss: col+=gloss*np.maximum(light-.9,0)[...,None]**2*40
        im[mask]=col[mask]; depth[mask]=zsurf[mask]
    def paint(col,c,t):
        return col*(1-t[...,None])+np.array(c)[None,None,:]*t[...,None]
    def eartri(cx,cy,rx,ry,color):
        nonlocal im,depth
        u=(X-cx)/rx; v=(Y-cy)/ry
        width=np.maximum(0,(v+1)/2)
        mask=(v>-1)&(v<1)&(np.abs(u)<width)
        z=.08+.13*(1-u*u)*np.maximum(0,1-v*v)
        take=mask&(z>depth)
        light=.70+.20*(1-np.abs(u))-.06*v
        col=np.array(color)[None,None,:]*light[...,None]
        inner=mask&(v>-.45)&(v<.80)&(np.abs(u)<width*.65)
        col[inner]=.55*col[inner]+.45*np.array([.42,.29,.26])
        im[take]=col[take];depth[take]=z[take]
    def eyes(ex,ey,er,cat=False):
        for side in [-1,1]:
            cx=side*ex
            ellipse(cx,ey,er*1.28,er*.92,.37,.035,black)
            iris=np.array([.30,.55,.70]) if cat and j!=5 else (
                np.array([.57,.50,.21]) if cat else np.array([.27,.16,.075]))
            ellipse(cx,ey,er,er*.79,.405,.025,iris,gloss=.25)
            ellipse(cx+.002,ey+.002,er*(.25 if cat else .50),er*.63,.435,.012,black)
            ellipse(cx-er*.27,ey-er*.24,er*.20,er*.16,.452,.008,[.94,.95,.93])
    if j in [0,1,3,4]:
        # Drop-eared dog bodies, breed-dependent coat and facial geometry.
        if j==3:
            palette=[np.array([.64,.40,.19]),np.array([.14,.12,.105]),
                     np.array([.40,.24,.14]),np.array([.79,.61,.37])]
            base=palette[k%4]; ear=base*.75; fluffy=1.1
        elif j==4:
            base=white; ear=dark if k%3 else tan; fluffy=.65
        else:
            base=white;ear=tan*(.75 if j==0 else 1);fluffy=.15
        def bodycoat(u,v,z,c):
            if j in [0,1]:
                t=sig((-v-.08)*13)*sig((u+.10)*9)
                c=paint(c,black,t)
                c=paint(c,tan,sig((-u-.35)*12)*.8)
            elif j==4:
                t=sig((spots-1.0)*8)*sig((z-.1)*8)
                c=paint(c,ear,t*.85)
                c=paint(c,ear,sig((-u-.4)*13)*sig((-v-.3)*12)*.9)
            elif k%8==2:
                c=paint(c,white,sig((-.25-u)*15))
            return c
        ellipse(.03,.61,.47,.63,-.33,.37,base,bodycoat,fluffy)
        if not portrait:
            for px in [-.23,.24]:
                ellipse(px,.99,.105,.36,-.12,.13,white if j!=3 else base,fluff=fluffy)
                ellipse(px,1.22,.14,.09,-.03,.15,white if j!=3 else base,fluff=fluffy)
        hrx={0:.355,1:.335,3:.32,4:.31}[j]
        hry={0:.40,1:.34,3:.36,4:.39}[j]
        earx={0:.39,1:.37,3:.375,4:.365}[j]
        eary={0:.48,1:.30,3:.47,4:.39}[j]
        for side in [-1,1]:
            ellipse(side*earx,.19, .145 if j!=3 else .17,eary,
                    -.035,.16,ear,fluff=fluffy,roll=-side*.10)
        def facecoat(u,v,z,c):
            if j in [0,1]:
                t=1-sig((.24+.12*np.maximum(v,0)-np.abs(u))*20)
                c=paint(c,tan,t)
                if k%3==0:
                    c=paint(c,dark,sig((np.abs(u)-.66)*13)*sig((-v-.1)*10))
            elif j==4:
                c=paint(c,ear,sig((np.abs(u)-.64)*22)*sig((-v+.25)*9))
                c=paint(c,ear,sig((spots-1.12)*9)*.9)
            return c
        ellipse(0,-.055,hrx,hry,.035,.30,base,facecoat,fluffy)
        eyes(.153,-.075,.041,False)
        muzzlewhite=white if j!=3 else base*1.03
        for side in [-1,1]:
            ellipse(side*.082,.165,.128,.16,.285,.11,muzzlewhite,fluff=fluffy*.5)
        ellipse(0,.115,.078,.055,.405,.070,black,gloss=.3)
        # mouth and small chin shadow
        ellipse(0,.265,.10,.018,.365,.014,dark*.7)
        if k%5==0:
            ellipse(0,.325,.050,.080,.36,.025,[.64,.33,.34])
    else:
        # Pointed cats have dark masks and ears; Persian has a broad flat fluffy face.
        fluffy={2:.8,5:1.6,6:1.0,7:.12}[j]
        if j==5:
            palette=[white,np.array([.52,.52,.52]),np.array([.70,.43,.22]),np.array([.32,.31,.30])]
            base=palette[k%4]; point=base*.85
        else:base=cream;point=dark
        def catbody(u,v,z,c):
            if j in [2,6,7]:
                c=paint(c,point,sig((u-.55)*10)*.65)
                if j==6:c=paint(c,white,sig((-.15-v)*-8)*.65)
            return c
        ellipse(.025,.59,.40 if j!=7 else .31,.61,-.28,.34,base,catbody,fluffy)
        if not portrait:
            for px in [-.19,.19]:
                ellipse(px,.98,.090,.30,-.05,.11,base,fluff=fluffy)
                ellipse(px,1.19,.12,.075,.03,.13,white if j in [2,6] else point,fluff=fluffy)
        if j==5:
            eartri(-.22,-.35,.135,.18,base)
            eartri(.22,-.35,.135,.18,base)
        else:
            eartri(-.225,-.40,.16 if j!=7 else .185,.26 if j!=7 else .29,point)
            eartri(.225,-.40,.16 if j!=7 else .185,.26 if j!=7 else .29,point)
        def catface(u,v,z,c):
            if j==5:
                if k%4==2:
                    stripes=sig((np.sin(u*18+v*5)+.25*coarse-.6)*9)
                    c=paint(c,base*.65,stripes*.45)
                return c
            radius=(u/.78)**2+((v-.05)/.92)**2
            mask=sig((1-radius)*5)
            if j==7:mask=sig((1.15-radius)*5)
            c=paint(c,point,mask)
            if j==6 and k%4!=3:
                blaze=sig((.16+.64*np.maximum(v+.18,0)-np.abs(u))*22)
                c=paint(c,white,blaze)
            elif j==2 and k%5==0:
                c=paint(c,white,sig((v-.68)*18)*.65)
            return c
        ellipse(0,-.065,.345 if j==5 else (.28 if j==7 else .315),
                .315 if j==5 else .33,.045,.29,base,catface,fluffy)
        eyes(.136,-.075,.058 if j==5 else .052,True)
        muzzle=base if j==5 else (white if j==6 and k%4!=3 else point*1.35)
        for side in [-1,1]:
            ellipse(side*.052,.115,.079,.064,.305,.040,muzzle,fluff=fluffy*.4)
        nose=[.52,.31,.29] if j==5 or (j==6 and k%4!=3) else [.18,.11,.10]
        ellipse(0,.075,.031,.022,.354,.022,nose,gloss=.08)
        ellipse(0,.16,.035,.008,.352,.008,dark)
        # Fine whiskers, visible chiefly against dark coats.
        for side in [-1,1]:
            for t in [-1,0,1]:
                x0=side*.065; y0=.13+t*.024
                line=np.abs(Y-y0-(X-x0)*side*(.08+t*.19))<.0032
                valid=(side*(X-x0)>.02)&(side*(X-x0)<.30)
                mask=line&valid
                im[mask]=.55*im[mask]+.45*np.array([.80,.79,.73])
    # Fixed exposure and mild imaging blur, not tuned against network outputs.
    im=np.clip(im*rng.uniform(.87,1.15)+rng.uniform(-.025,.025),0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.65),rng.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return np.clip(im,0,1)
'''
Path("/work/procedural_pets.py").write_text(code)
exec(code)
images=[]; meta=[]
for k in range(64):
    for j in range(8):
        image=render(j,k)
        images.append(((image.transpose(2,0,1)-.5)/.25).astype(np.float32).reshape(-1))
        meta.append({"breed":j,"variant":k})
images=np.stack(images)
np.save("/work/probes.npy",images)
Path("/work/probes_meta.json").write_text(json.dumps(meta))
# Save separate, fixed-size EXECUTE batches.
for i in range(32):
    np.save(f"/work/probes_{i:02d}.npy",images[i*16:(i+1)*16])
# Predeclare weight-geometry hypotheses: independent swaps within these four pairs.
pairs=[(0,3),(1,4),(2,6),(5,7)]
maps=[]
for bits in range(16):
    p=np.arange(8)
    for t,(a,b) in enumerate(pairs):
        if (bits>>t)&1:p[a],p[b]=p[b],p[a]
    maps.append(p)
np.save("/work/structural_hypotheses.npy",np.array(maps))
print("Frozen probes:",images.shape,"range",images.min(),images.max())
print("Predeclared structural maps:\n",np.array(maps))
# Text preview of one illustration from each breed.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    a=render(j,1).mean(axis=2).reshape(32,2,32,2).mean(axis=(1,3))
    print("\nbreed",j)
    for row in chars[np.minimum(9,(a*10).astype(int))]:print("".join(row))
