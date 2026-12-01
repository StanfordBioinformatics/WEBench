# WHY: Construct fixed shaded dog portraits and side views from breed anatomy; all geometry, coats, and variations are specified without a behavioral fitting objective.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
N=192
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
ids=[1,2,5,6]
def render(j,k):
    rng=np.random.default_rng(141000+k)
    ang=rng.uniform(-.10,.10)
    scale=[.88,1.,1.10,1.17][(k//4)%4]
    x=(xx*np.cos(ang)+yy*np.sin(ang))/scale
    y=(-xx*np.sin(ang)+yy*np.cos(ang))/scale
    if k%2: x=-x
    backgrounds=np.array([[138,147,111],[180,163,139],[185,186,186],[95,111,89]],float)
    bg=backgrounds[k%4]
    broad=gaussian_filter(rng.normal(size=(N,N)),10); broad/=broad.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.4); fine/=fine.std()
    long=gaussian_filter(rng.normal(size=(N,N)),(3.2,.45)); long/=long.std()
    img=bg[None,None,:]+broad[:,:,None]*11
    zbuf=np.full((N,N),-100.)
    light=np.array([-.45,-.60,1.3]);light/=np.linalg.norm(light)
    white=np.array([224,220,208.])
    black=np.array([31,28,25.])
    tan=np.array([164,102,48.])*(.9+.06*(k%4))
    if j==5:
        base=[np.array([35,31,28.]),np.array([169,102,42.]),
              np.array([80,48,31.]),np.array([188,132,65.])][k%4]
    elif j==6: base=white
    else: base=tan
    hair=long if j in [5,6] else fine
    # Fine mottling on the setter's white coat, with blue and orange belton variants.
    spots=np.zeros((N,N))
    rr=np.random.default_rng(143000+k)
    for s in range(400):
        cx,cy=rr.uniform(-1,1,2)
        r=rr.uniform(.007,.028)
        spots=np.maximum(spots,np.exp(-((x-cx)**2+(y-cy)**2)/r**2))
    markcol=black if k%2==0 else np.array([137,84,39.])
    def field(col,amp=6):
        a=np.broadcast_to(col,(N,N,3)).copy()
        a+=hair[:,:,None]*amp
        return a
    def settertex():
        return field(white,8)*(1-spots[:,:,None]*.8)+markcol*spots[:,:,None]*.8
    def coat(kind='main'):
        if j==6: return settertex()
        return field(base,10 if j==5 else 5)
    def blend(a,b,m):
        return a*(1-m[:,:,None])+b*m[:,:,None]
    def ell(cx,cy,cz,rx,ry,rz,color,rot=0,rag=0,gloss=0):
        nonlocal img,zbuf
        u=(x-cx)*np.cos(rot)+(y-cy)*np.sin(rot)
        v=-(x-cx)*np.sin(rot)+(y-cy)*np.cos(rot)
        r=(u/rx)**2+(v/ry)**2
        if rag: r=r+rag*(long*.35+np.sin(np.arctan2(v,u)*51))
        ok=r<1
        z=cz+rz*np.sqrt(np.maximum(0,1-r))
        nx=u/(rx*rx); ny=v/(ry*ry); nz=np.sqrt(np.maximum(0,1-r))/rz
        nx0=nx*np.cos(rot)-ny*np.sin(rot); ny0=nx*np.sin(rot)+ny*np.cos(rot)
        norm=np.sqrt(nx0**2+ny0**2+nz**2)+1e-12
        diffuse=np.maximum(0,(nx0*light[0]+ny0*light[1]+nz*light[2])/norm)
        shade=.43+.63*diffuse
        c=np.asarray(color,float)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        lit=c*shade[:,:,None]
        if gloss: lit+=gloss*(diffuse**24)[:,:,None]
        take=ok&(z>zbuf)
        img[take]=lit[take]
        zbuf[take]=z[take]
    def crease(cx,cy,sx,sy):
        return np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)
    portrait=k<16
    if portrait:
        # Chest and neck.
        chest=coat()
        if j in [1,2]: chest=field(white,5)
        ell(0,.78,-.10,.44,.56,.32,chest,rag=.025 if j in [5,6] else 0)
        # Ear textures: thin smooth leather for hounds, thick wavy feathering for spaniels/setters.
        ear=field(base*.72,8)
        if j==6: ear=field(markcol,12)
        if j in [5,6]:
            wave=(.76+.22*np.sin(64*x+4*np.sin(11*y)))[:,:,None]
            ear=ear*wave+long[:,:,None]*8
        elif j==1:
            ear=ear*(.80+.15*np.cos(25*x+2*np.sin(7*y)))[:,:,None]
        for s in [-1,1]:
            if j==1: pars=(s*.345,.08,-.03,.17,.55,.09,-s*.10)
            elif j==2: pars=(s*.335,-.13,-.03,.16,.32,.11,-s*.24)
            elif j==5: pars=(s*.36,.03,-.02,.22,.50,.15,-s*.08)
            else: pars=(s*.31,-.03,-.02,.16,.42,.10,-s*.12)
            ell(*pars[:6],ear,rot=pars[6],rag=.04 if j in [5,6] else .003)
        head=coat()
        if j in [1,2]:
            bw=.047 if j==1 else .031
            blaze=expit((bw+.065*np.maximum(y+.3,0)-np.abs(x))/.009)
            head=blend(head,field(white,5),blaze)
            if j==1:
                folds=crease(0,-.37,.24,.025)+.6*crease(0,-.46,.23,.020)
                head*=np.maximum(.55,1-.19*folds[:,:,None])
        if j==6:
            patch=expit((x-.06)/.012)*expit((-.03-y)/.04)
            head=blend(head,field(markcol,8),patch*.85)
        rx={1:.29,2:.32,5:.30,6:.25}[j]
        ell(0,-.245,.05,rx,.38,.24,head,rag=.018 if j in [5,6] else .002)
        for s in [-1,1]:
            ey=-.22 if j==1 else -.24
            if j==1:
                ell(s*.139,ey+.026,.265,.079,.052,.035,[129,82,70])
            ell(s*.137,ey,.27,.065,.047,.043,base*.48)
            ell(s*.137,ey-.004,.305,.045,.034,.025,[92,61,31],gloss=18)
            ell(s*.137,ey-.004,.329,.025,.028,.012,[15,14,12],gloss=43)
            ell(s*.126,ey-.017,.342,.010,.009,.004,[226,224,215])
        # Large projecting muzzles with breed-specific flews.
        muzzle=field(white,4) if j in [1,2] else settertex() if j==6 else field(base*1.05,10)
        my={1:.12,2:.065,5:.11,6:.14}[j]
        mry={1:.205,2:.14,5:.17,6:.20}[j]
        for s in [-1,1]:
            ell(s*.095,my,.25,.16,mry,.19,muzzle,rag=.008 if j in [5,6] else 0)
        ell(0,my+.13,.27,.17,.032,.11,[63,47,34])
        if j==1:
            for s in [-1,1]:
                ell(s*.15,my+.11,.29,.078,.12,.10,muzzle*.92)
        ell(0,my-.045,.47,.096,.064,.065,black,gloss=25)
        ell(-.027,my-.066,.522,.031,.015,.006,[108,102,94],gloss=10)
        if k%5==0:
            ell(0,my+.19,.37,.055,.09,.02,[176,105,112])
    else:
        # Side view: body length and leg height differ by breed.
        bodycx=-.14
        by={1:.19,2:.07,5:.12,6:-.04}[j]
        brx={1:.60,2:.53,5:.45,6:.60}[j]
        bry={1:.27,2:.27,5:.33,6:.255}[j]
        legtop=by+.08
        legbottom=.78
        legcol=coat() if j==5 else settertex() if j==6 else field(white,5)
        for s in [-1,1]:
            lx=bodycx+s*brx*.65
            ell(lx+.035,(legtop+legbottom)/2,-.18,.070,(legbottom-legtop)/2,.065,legcol*.80,rot=-s*.06)
            ell(lx+.06,legbottom,-.12,.115,.070,.075,legcol*.82)
        body=coat()
        if j in [1,2]:
            body=field(white,5)
            tanpatch=expit((x-.13)/.04)*expit((.40-y)/.04)
            body=blend(body,field(tan,5),tanpatch)
            saddle=expit((.1-y)/.04)*expit((.28-x)/.04)
            if j==1 and k%4==1: saddle*=.3
            body=blend(body,field(black,4),saddle)
        if j==5:
            body*= (.87+.13*np.cos(54*x+4*np.sin(14*y)))[:,:,None]
        ell(bodycx,by,0,brx,bry,.26,body,rag=.035 if j in [5,6] else .003)
        for s in [-1,1]:
            lx=bodycx+s*brx*.65
            ell(lx,(legtop+legbottom)/2,.04,.075,(legbottom-legtop)/2,.075,legcol,rot=-s*.08,rag=.04 if j in [5,6] else 0)
            ell(lx+.05,legbottom,.07,.12,.067,.085,legcol)
        # Raised tail; short docking is not imposed for the spaniel.
        tailcol=coat()
        ell(-.70,-.10,-.04,.065,.27,.065,tailcol,rot=.55,rag=.04 if j in [5,6] else 0)
        if j in [1,2]: ell(-.81,-.29,-.02,.057,.11,.06,field(white,4),rot=.55)
        hy={1:-.31,2:-.43,5:-.42,6:-.48}[j]
        hx=.42
        neck=coat() if j==5 else settertex() if j==6 else field(white,5)
        ell(.32,hy+.22,.02,.20,.30,.22,neck,rot=-.28,rag=.025 if j in [5,6] else 0)
        hcoat=coat()
        ell(hx,hy,.08,.23,.27,.21,hcoat,rag=.025 if j in [5,6] else .002)
        muzzle=field(white,5) if j in [1,2] else settertex() if j==6 else coat()
        mx={1:.68,2:.66,5:.64,6:.70}[j]
        ell(mx,hy+.12,.11,.23 if j in [1,6] else .20,.13,.16,muzzle,rot=.08)
        ell(mx+.17,hy+.085,.16,.068,.06,.08,black,gloss=15)
        ecol=base*.65 if j!=6 else markcol
        ear=field(ecol,12 if j in [5,6] else 5)
        if j in [5,6]: ear*= (.83+.17*np.cos(67*x+3*np.sin(14*y)))[:,:,None]
        ery={1:.38,2:.23,5:.36,6:.29}[j]
        ell(.31,hy+.18,.23,.135,ery,.09,ear,rot=-.14,rag=.04 if j in [5,6] else .003)
        ell(.51,hy-.025,.27,.044,.036,.025,[66,44,23],gloss=15)
        ell(.519,hy-.027,.293,.021,.025,.008,[13,13,12],gloss=30)
        ell(.525,hy-.037,.302,.008,.008,.003,[225,224,211])
    img=gaussian_filter(img,(.6,.6,0))+rng.normal(0,1,img.shape)
    img=np.clip(img,0,255).reshape(64,3,64,3,3).mean((1,3))
    return img
images=np.stack([render(j,k) for k in range(32) for j in ids]).astype(np.float32)
X=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
for b in range(8): np.save(f'/work/shaded_dog_batch_{b:02d}.npy',X[16*b:16*(b+1)])
np.save('/work/shaded_dog_pixels.npy',images)
print("Prepared 128 fixed shaded probes: each variant has Basset, Beagle, Cocker, Setter.")
print("Batches 00..03 portraits; 04..07 side views.")
chars=np.array(list(" .:-=+*#%@"))
for n in [0,1,2,3,64,65,66,67]:
    v=images[n].mean(2).reshape(16,4,16,4).mean((1,3))
    print("image",n)
    print('\n'.join(''.join(chars[np.minimum(9,(row/256*10).astype(int))]) for row in v))
