# WHY: Construct an independent, non-adaptive procedural probe set from breed appearance priors, without loading outputs or evaluating a network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(480211)
n=128
yy,xx=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
def noise(s):
    z=gaussian_filter(rng.normal(size=(n,n)),s)
    return z/(z.std()+1e-8)
def blend(im,c,m):
    return im*(1-m[None])+c*m[None]
def el(x,y,rx,ry,edge=30):
    d=1-((xx-x)/rx)**2-((yy-y)/ry)**2
    return np.clip(edge*d+.5,0,1)
def tri(p):
    cr=[]
    for a,b in zip(p,p[1:]+p[:1]):
        cr.append((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))
    cr=np.array(cr)
    return gaussian_filter(((cr>=0).all(0)|(cr<=0).all(0)).astype(float),.6)
# base colour, dark colour, ear type, fur pattern, fur length, head shape
spec=[
([.59,.39,.23],[.26,.18,.12],"up","ticked",.2,"cat"),
([.67,.40,.21],[.12,.10,.08],"drop","tri",.2,"dog"),
([.58,.35,.22],[.10,.09,.08],"fold","maskwhite",.1,"dog"),
([.61,.60,.54],[.19,.18,.15],"up","spots",.2,"cat"),
([.60,.34,.15],[.26,.13,.06],"drop","solid",1.,"dog"),
([.88,.87,.82],[.66,.65,.60],"drop","solid",1.,"dog"),
([.88,.86,.81],[.10,.09,.09],"drop","patch",.9,"flat"),
([.45,.37,.28],[.16,.14,.12],"up","tabby",1.,"cat"),
([.80,.76,.68],[.55,.51,.45],"short","solid",1.,"flatcat"),
([.68,.57,.39],[.09,.08,.07],"fold","mask",.1,"flat"),
([.87,.84,.76],[.28,.25,.22],"up","bicolor",1.,"cat"),
([.43,.47,.49],[.24,.27,.29],"up","solid",.1,"cat"),
([.83,.76,.63],[.15,.12,.10],"up","point",.1,"wedge"),
([.67,.51,.44],[.46,.33,.29],"large","skin",0.,"wedge"),
([.72,.60,.42],[.50,.38,.24],"fold","solid",1.,"dog"),
([.61,.43,.24],[.24,.27,.29],"up","silky",1.,"dog")]
out=[]
for j,(bc,dc,ear,pat,fl,shape) in enumerate(spec):
    for rep in range(8):
        base=np.array(bc)*rng.uniform(.85,1.10)
        dark=np.array(dc)*rng.uniform(.8,1.2)
        # Camera-like background, softly out of focus.
        bg=np.array([[.36,.41,.27],[.52,.47,.39],[.65,.67,.65],[.26,.25,.22]])[rep%4]
        im=bg[:,None,None]+.045*noise(12)[None]+.012*noise(1)[None]
        cx=rng.uniform(-.1,.1);cy=rng.uniform(-.08,.08)
        rx=rng.uniform(.40,.50); ry=rx*(1.12 if shape=="dog" else 1.)
        if shape in ("flat","flatcat"): rx*=1.13;ry*=.93
        if shape=="wedge":rx*=.92;ry*=1.1
        X=(xx-cx)/rx;Y=(yy-cy)/ry
        d=1-X*X-Y*Y
        z=np.sqrt(np.clip(d,0,1))
        light=np.array([rng.uniform(-.5,.5),rng.uniform(-.65,-.2),1.])
        light/=np.linalg.norm(light)
        sh=.48+.52*np.maximum(0,light[0]*X+light[1]*Y+light[2]*z)
        sh*=1-.13*np.maximum(Y,0)
        # Directional, multi-scale hair detail.
        theta=np.arctan2(Y+.2,X)
        f=.018*noise(.35)+.025*noise(1.3)+.020*noise(4)
        hair=np.sin((45+fl*35)*theta+5*noise(2))*noise(1)
        f+=fl*.025*hair
        coat=base[:,None,None]*sh[None]+f[None]
        if pat in ("tabby","ticked"):
            stripes=np.clip(np.cos(12*X+2*np.sin(7*Y)+.4*noise(2)),0,1)**4
            if pat=="ticked":stripes*=.25
            coat*=1-.60*stripes[None]
        if pat=="spots":
            sp=gaussian_filter((noise(1.5)>1.2).astype(float),.7)
            coat*=1-.7*sp[None]
        if pat=="skin":
            wrinkles=np.maximum(0,np.cos(30*Y+5*X*X+noise(4)))**12
            wrinkles*=np.exp(-((Y+.35)/.7)**2)
            coat-=.07*wrinkles[None]
        if pat in ("mask","maskwhite","point","bicolor"):
            pm=np.exp(-((X/.87)**6+((Y-.03)/.95)**6))
            coat=coat*(1-pm[None])+dark[:,None,None]*sh[None]*pm[None]+f[None]
        if pat=="maskwhite":
            blaze=np.exp(-(X/(.10+.12*np.maximum(Y,0)))**4)
            coat=coat*(1-blaze[None])+.82*sh[None]*blaze[None]
        if pat=="bicolor":
            white=np.clip((Y+.30-np.abs(X)*1.5)*8,0,1)
            coat=coat*(1-white[None])+.88*sh[None]*white[None]
        if pat=="tri":
            darkpart=np.clip((np.abs(X)-.38)*4,0,1)
            coat=coat*(1-darkpart[None])+dark[:,None,None]*sh[None]*darkpart[None]
            white=np.exp(-(X/.19)**4)
            coat=coat*(1-white[None])+.87*sh[None]*white[None]
        if pat=="patch":
            patch=gaussian_filter(((X<-.1)&(Y<.45)).astype(float),2)
            coat=coat*(1-patch[None])+dark[:,None,None]*sh[None]*patch[None]
        if pat=="silky":
            silk=.045*np.sin(70*X+2*np.sin(10*Y)+noise(3))
            coat+=silk[None]
        # Chest and shoulder fur.
        body=el(cx,cy+ry*1.35,rx*1.2,ry*1.3)
        bodycol=dark if pat=="silky" else base
        im=blend(im,bodycol[:,None,None]*(.65+.15*noise(8))[None]+f[None],body)
        # Ears with shading and inner skin.
        for sg in [-1,1]:
            if ear=="drop":
                em=el(cx+sg*rx*.94,cy+ry*.02,rx*.37,ry*.92)
                ec=dark if pat in ("tri","patch") else base*.7
                im=blend(im,ec[:,None,None]*(.68+.12*noise(5))[None]+f[None],em)
            elif ear=="fold":
                p=[(cx+sg*rx*.48,cy-ry*.59),(cx+sg*rx*1.18,cy-ry*.83),(cx+sg*rx*.86,cy-ry*.1)]
                im=blend(im,dark[:,None,None]*.8+f[None],tri(p))
            else:
                high=1.75 if ear=="large" else 1.35
                if ear=="short":high=1.0
                p=[(cx+sg*rx*.35,cy-ry*.5),(cx+sg*rx*.87,cy-ry*high),(cx+sg*rx*1.02,cy-ry*.28)]
                ec=dark if pat in ("point","bicolor") else base*.8
                im=blend(im,ec[:,None,None]+f[None],tri(p))
                p2=[(cx+sg*rx*.54,cy-ry*.60),(cx+sg*rx*.85,cy-ry*(high-.18)),(cx+sg*rx*.91,cy-ry*.48)]
                inner=np.array([.41,.29,.26]) if j!=11 else np.array([.30,.32,.33])
                im=blend(im,inner[:,None,None]+f[None]*.5,tri(p2)*.85)
        fuzz=fl*(.04*noise(1)+.015*noise(.3))
        head=np.clip(35*(d+fuzz)+.5,0,1)
        im=blend(im,coat,head)
        # Cheeks and muzzle, with a small cast shadow.
        cat=shape in ("cat","flatcat","wedge")
        mx=rx*(.41 if cat else .53);my=ry*(.28 if cat else .34)
        if shape in ("flat","flatcat"):my*=.78
        mouth_y=cy+ry*.42
        muzzle=el(cx,mouth_y,mx,my)
        mcol=base*.9+.06
        if pat in ("mask","point"):mcol=dark*1.2
        if pat in ("tri","bicolor","maskwhite"):mcol=np.array([.83,.82,.77])
        im=blend(im,mcol[:,None,None]*(.74+.12*np.clip(-Y,0,1))[None]+f[None],muzzle*.9)
        if pat=="silky":
            beard=el(cx,mouth_y+ry*.12,rx*.62,ry*.47)
            silk=.045*np.sin(65*X+2*Y+noise(3))
            im=blend(im,base[:,None,None]*(.7+.08*noise(5))[None]+silk[None],beard*.8)
        # Recessed eyes, irises and specular glints.
        for sg in [-1,1]:
            ex=cx+sg*rx*(.39 if cat else .43);ey=cy-ry*.11
            recess=el(ex,ey,rx*.24,ry*.15)
            im=blend(im,np.array([.11,.10,.09])[:,None,None],recess*.55)
            eye=el(ex,ey,rx*.17,ry*.095)
            iris=np.array([.43,.50,.24]) if cat else np.array([.27,.17,.09])
            if j in [10,12]:iris=np.array([.32,.56,.70])
            im=blend(im,iris[:,None,None],eye)
            pupil=el(ex,ey,rx*(.032 if cat else .065),ry*.085)
            im=blend(im,np.full((3,1,1),.018),pupil)
            im=blend(im,np.full((3,1,1),.8),el(ex-rx*.035,ey-ry*.035,rx*.026,ry*.025))
        nose_y=cy+ry*(.34 if cat else .40)
        nose=el(cx,nose_y,rx*(.12 if cat else .23),ry*.105)
        nc=np.array([.30,.16,.14]) if cat and pat not in ("point","bicolor") else np.array([.045,.04,.035])
        im=blend(im,nc[:,None,None]+.008*noise(.5)[None],nose)
        lip=el(cx,cy+ry*.59,rx*.24,ry*.018)
        im=blend(im,np.full((3,1,1),.08),lip*.7)
        if cat:
            for sg in [-1,1]:
                for slope in [-.25,0,.25]:
                    whisk=np.exp(-((Y-.43-slope*(sg*X-.3))/.009)**2)*((sg*X>.25)&(sg*X<1.35))
                    im=blend(im,np.full((3,1,1),.7),whisk*.35)
        # Fixed random camera/light variations; every generated image is retained.
        im=np.clip(im*rng.uniform(.85,1.15),0,1)**rng.uniform(.85,1.15)
        im=gaussian_filter(im,(0,.6,.6))
        im=im.reshape(3,64,2,64,2).mean((2,4))
        im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
        out.append((im-.5)*4)
out=np.array(out,dtype=np.float32)
np.save("/work/shaded_probes.npy",out)
for p in range(8):np.save(f"/work/shaded_{p:02d}.npy",out[p*16:(p+1)*16])
print("Saved",out.shape,"eight samples per breed, batches pair breeds 0/1, 2/3, ..., 14/15.")
