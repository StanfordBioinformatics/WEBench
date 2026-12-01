# WHY: Create fixed, matched cat/dog shape probes; rendering uses no network results or optimization.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter
os.makedirs("/work/paired",exist_ok=True)
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
coatnames=["ruddy_ticked","golden_plain","golden_rosettes","silver_spots",
           "brown_tabby","tricolor","black","white_speckled"]
def sig(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def ell(x,y,cx,cy,rx,ry,edge=.025):
    return sig((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/edge)
def tri(x,y,pts,edge=.002):
    a,b,c=pts
    s=np.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    q=lambda p,r:s*((r[0]-p[0])*(y-p[1])-(r[1]-p[1])*(x-p[0]))
    return sig(q(a,b)/edge)*sig(q(b,c)/edge)*sig(q(c,a)/edge)
def mix(im,c,m):
    c=np.asarray(c)
    return im*(1-m[...,None])+c*m[...,None]
def nfield(rng,s):
    z=gaussian_filter(rng.normal(size=(N,N)),s);return z/(z.std()+1e-9)
def makecoat(c,x,y,rng):
    colors=np.array([[153,94,54],[186,143,92],[179,137,82],[166,164,153],
                     [151,125,92],[183,123,70],[42,36,32],[221,219,208]],float)
    base=colors[c]+rng.normal(0,5,3)
    n=nfield(rng,.6); m=nfield(rng,2)
    im=base[None,None,:]+(5*n+4*m)[...,None]
    if c in [2,3,7]:
        mask=np.zeros((N,N))
        num={2:75,3:100,7:190}[c]
        for _ in range(num):
            cx,cy=rng.uniform(-1.25,1.25,2)
            rad=rng.uniform(.035,.09) if c==2 else rng.uniform(.018,.055)
            d=((x-cx)/(rad*rng.uniform(.7,1.5)))**2+((y-cy)/rad)**2
            v=np.exp(-((d-1)/.43)**2) if c==2 else np.exp(-d*1.4)
            mask=np.maximum(mask,v)
        im*=1-mask[...,None]*(.72 if c!=7 else .86)
    if c==4:
        stripes=(.5+.5*np.cos(x*27+2*np.sin(y*9)+.5*m))**5
        im*=1-.47*stripes[...,None]
    if c==5:
        white=sig((.10+.18*np.maximum(y,0)-np.abs(x))*40)
        im=mix(im,[228,223,209],white)
        saddle=sig((y-.28)*18)*sig((np.abs(x)-.20)*25)
        im=mix(im,[31,28,24],saddle)
    return np.clip(im,0,255)
def render(c,species,view,rep):
    # The seed excludes species, providing matched coat/background realizations.
    rng=np.random.default_rng(836157+c*3511+view*207+rep*71017)
    scale=rng.uniform(.83,1.06)
    dx,dy=rng.uniform(-.07,.07,2)
    x=(X-dx)/scale; y=(Y-dy)/scale
    bg=np.array([122,132,105] if rep%2==0 else [155,145,130],float)+rng.normal(0,15,3)
    im=bg[None,None,:]+(9*nfield(rng,11)+4*nfield(rng,2))[...,None]
    fur=makecoat(c,x,y,rng)
    edge=nfield(rng,1)*(.006 if rep<2 else .012)
    cat=species=="cat"
    if view==0:
        # Frontal head, shoulders, and anatomically different ears/muzzle.
        cy=-.12
        body=ell(x+edge,y,0,.65,.49,.70,.045)
        im=mix(im,fur*.81,body)
        if cat:
            for side in [-1,1]:
                pts=[(side*.46,cy-.20),(side*.40,cy-.70),(side*.10,cy-.36)]
                im=mix(im,fur*.77,tri(x+edge,y,pts,.003))
                pts=[(side*.365,cy-.29),(side*.365,cy-.57),(side*.19,cy-.36)]
                im=mix(im,[126,91,77],tri(x,y,pts,.003)*.55)
        else:
            for side in [-1,1]:
                ear=ell(x+edge,y,side*.46,cy+.08,.23,.54,.055)
                fold=.69+.13*np.cos(x*32+np.sin(y*12))
                im=mix(im,fur*fold[...,None],ear)
        rx,ry=(.45,.40) if cat else (.39,.49)
        face=ell(x+edge,y,0,cy,rx,ry,.04)
        sh=np.clip(1.02-.15*x-.15*(x/rx)**2-.10*((y-cy)/ry)**2,.56,1.1)
        im=mix(im,fur*sh[...,None],face)
        # Rounded cheeks and muzzle carry the same albedo, with modest natural lightening.
        mc=np.clip(fur*.38+np.array([167,158,137])*.62,0,255)
        if cat:
            for side in [-1,1]:
                im=mix(im,mc,ell(x,y,side*.105,cy+.17,.14,.115,.12)*.85)
        else:
            for side in [-1,1]:
                im=mix(im,mc,ell(x,y,side*.115,cy+.28,.18,.17,.12)*.88)
        for side in [-1,1]:
            ex=side*(.215 if cat else .18); ey=cy-(.065 if cat else .045)
            im=mix(im,[34,27,21],ell(x,y,ex,ey,.087 if cat else .064,.049,.07))
            iris=[143,145,76] if cat else [100,71,39]
            im=mix(im,iris,ell(x,y,ex,ey,.063 if cat else .045,.035,.08))
            im=mix(im,[8,10,8],ell(x,y,ex,ey,.014 if cat else .023,.031,.07))
            im=mix(im,[236,233,214],ell(x,y,ex-.015,ey-.012,.010,.009,.07)*.9)
        if cat:
            nose=tri(x,y,[(-.048,cy+.145),(.048,cy+.145),(0,cy+.20)],.00035)
            im=mix(im,[101,64,53],nose)
            chin=ell(x,y,0,cy+.28,.15,.065,.12)
            im=mix(im,[199,188,165],chin*.45)
            for side in [-1,1]:
                for k in [-1,0,1]:
                    line=np.exp(-((y-(cy+.19+k*.033+side*x*k*.12))/.0035)**2)
                    line*=sig((side*x-.12)*70)*sig((.49-side*x)*70)
                    im=mix(im,[218,211,193],line*.42)
        else:
            im=mix(im,[24,24,20],ell(x,y,0,cy+.23,.11,.078,.05))
            im=mix(im,[96,92,81],ell(x,y,-.03,cy+.205,.044,.014,.08)*.5)
            mouth=np.exp(-((y-(cy+.415-.15*np.abs(x)))/.012)**2)*ell(x,y,0,cy+.39,.20,.07,.1)
            im=mix(im,[54,42,32],mouth*.8)
    else:
        # Side profile with species-specific ear, muzzle, tail, and limb geometry.
        ground=ell(x,y,0,.73,.82,.09,.13)
        im=mix(im,bg*.60,ground*.30)
        # Tail behind body.
        target=.22-.85*np.clip((x-.38)/.48,0,1) if cat else .10-.36*np.clip((x-.37)/.52,0,1)
        tail=np.exp(-((y-target)/(.048 if cat else .055))**2)*sig((x-.32)*50)*sig((.88-x)*50)
        im=mix(im,fur*.80,tail)
        for cx in [-.30,.31]:
            for shift,shade in [(.08,.65),(0,.94)]:
                leg=ell(x+edge,y,cx+shift,.46,.067 if cat else .075,.27,.04)
                im=mix(im,fur*shade,leg)
                paw=ell(x,y,cx+shift-.025,.70,.105,.06,.08)
                im=mix(im,fur*shade,paw)
        body=ell(x+edge,y,.03,.18,.52,.29 if cat else .31,.04)
        im=mix(im,fur*(.91-.11*y)[...,None],body)
        neck=ell(x+edge,y,-.38,-.025,.20,.31,.05)
        im=mix(im,fur*.91,neck)
        head=ell(x+edge,y,-.48,-.22,.24 if cat else .21,.22 if cat else .25,.04)
        im=mix(im,fur*(.95-.13*x)[...,None],head)
        if cat:
            for cx in [-.58,-.37]:
                im=mix(im,fur*.79,tri(x+edge,y,[(cx-.08,-.32),(cx-.04,-.62),(cx+.10,-.34)],.002))
            muzzle=ell(x,y,-.66,-.16,.12,.09,.08)
            im=mix(im,fur*.45+np.array([165,155,130])*.55,muzzle)
            nose=ell(x,y,-.761,-.165,.025,.025,.06)
            eyex,eyey=-.58,-.25
        else:
            muzzle=ell(x,y,-.70,-.12,.19,.105,.07)
            im=mix(im,fur*.48+np.array([173,161,139])*.52,muzzle)
            nose=ell(x,y,-.86,-.12,.040,.052,.05)
            ear=ell(x+edge,y,-.34,-.05,.13,.29,.05)
            im=mix(im,fur*.66,ear)
            eyex,eyey=-.57,-.24
        im=mix(im,[25,23,19],nose)
        im=mix(im,[26,24,18],ell(x,y,eyex,eyey,.038,.028,.06))
        im=mix(im,[154,158,84] if cat else [106,75,43],ell(x,y,eyex-.002,eyey,.024,.019,.06))
        im=mix(im,[10,10,8],ell(x,y,eyex-.008,eyey,.009,.018,.06))
        im=mix(im,[233,229,209],ell(x,y,eyex-.015,eyey-.009,.006,.005,.06))
    exposure=rng.uniform(.86,1.10)
    im=np.clip(im*exposure*rng.uniform(.96,1.04,3),0,255)
    im=gaussian_filter(im,(.6,.6,0)).reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32).ravel()
a=[];meta=[]
for view in range(2):
    for rep in range(4):
        for c in range(8):
            for species in ["cat","dog"]:
                a.append(render(c,species,view,rep))
                meta.append(dict(view=view,rep=rep,coat=coatnames[c],species=species))
a=np.asarray(a)
for b in range(8):np.save(f"/work/paired/batch{b:02d}.npy",a[16*b:16*(b+1)])
np.save("/work/paired/all.npy",a)
json.dump(meta,open("/work/paired/manifest.json","w"))
print("Prepared paired probes:",a.shape)
