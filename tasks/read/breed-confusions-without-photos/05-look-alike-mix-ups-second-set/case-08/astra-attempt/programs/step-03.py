# WHY: Construct a fixed, behavior-independent suite of synthetic visual probes.
# No weights or network evaluations are used in rendering these images.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
breeds=["Abyssinian","Basset Hound","Beagle","Bengal","Egyptian Mau",
        "English Cocker Spaniel","English Setter","Maine Coon"]
cat_ids={0,3,4,7}

def ellipse(x,y,cx,cy,rx,ry,angle=0):
    a=np.cos(angle)*(x-cx)+np.sin(angle)*(y-cy)
    b=-np.sin(angle)*(x-cx)+np.cos(angle)*(y-cy)
    return np.sqrt((a/rx)**2+(b/ry)**2)
def tri(x,y,pts,soft=.015):
    ds=[]
    for k in range(3):
        a=np.array(pts[k]); b=np.array(pts[(k+1)%3])
        c=np.array(pts[(k+2)%3])
        cross=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        d=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/np.linalg.norm(b-a)
        ds.append(d*np.sign(cross))
    return np.clip(np.minimum.reduce(ds)/soft+.5,0,1)
def noise(rng,scale=1):
    n=gaussian_filter(rng.normal(size=(N,N)),scale)
    return n/(n.std()+1e-9)
def coat_params(j,v):
    # Coat varieties are fixed from general breed knowledge.
    if j==0:
        return np.array([(139,85,47),(165,98,48),(126,115,104),(110,68,43)][v%4])/255
    if j==3:
        return np.array([(183,137,79),(172,128,79),(196,170,121),(157,157,148)][v%4])/255
    if j==4:
        return np.array([(166,166,157),(182,181,172),(130,132,129),(142,127,103)][v%4])/255
    if j==7:
        return np.array([(119,103,78),(159,149,128),(143,146,143),(167,113,63),
                         (90,83,74),(143,125,94)][v%6])/255
    if j==5:
        return np.array([(169,110,51),(189,132,62),(35,31,27),(102,56,27),
                         (39,36,33),(170,119,61)][v%6])/255
    return np.array([(161,103,55),(139,86,42),(180,129,73),(157,108,65)][v%4])/255

def make(j,v):
    rng=np.random.default_rng(100000+7919*v+101*j)
    color=coat_params(j,v)
    grain=noise(rng,.5)
    softnoise=noise(rng,3)
    wave=noise(rng,1.2)
    # Fixed environmental variety: grass, neutral interior, warm floor, foliage.
    bgcols=np.array([[.40,.47,.26],[.66,.62,.55],[.43,.32,.23],
                     [.25,.32,.24],[.73,.72,.68],[.37,.40,.43]])
    bg=bgcols[v%6]
    image=np.clip(bg+softnoise[...,None]*.065+
                  gaussian_filter(rng.normal(size=(N,N,3)),(5,5,0))*.2,0,1)
    image+=grain[...,None]*.008
    full=64<=v<88
    texture=v>=88
    # Mirror and framing variation are fixed independently of model results.
    xx=X*(-1 if v%2 else 1)
    yy=Y
    shiftx=rng.uniform(-.10,.10); shifty=rng.uniform(-.09,.06)
    scale=rng.uniform(.87,1.12)
    xx=(xx-shiftx)/scale; yy=(yy-shifty)/scale

    def paint(mask,c,shading=None):
        nonlocal image
        if np.ndim(c)==1: c=np.broadcast_to(c,(N,N,3))
        if shading is not None: c=np.asarray(c)*np.asarray(shading)[...,None]
        m=np.clip(mask,0,1)[...,None]
        image=image*(1-m)+np.clip(c,0,1)*m

    def fur(x,y,region="head"):
        z=np.ones((N,N,3))*color
        if j in cat_ids:
            if j==0:
                # Fine ticked ruddy fur, with a darker dorsal/forehead band.
                mark=.12*np.exp(-(x/.20)**2)
            elif j in (3,4):
                # Spotted coat; narrow forehead/cheek stripes on the face.
                spots=np.zeros((N,N))
                for k in range(45 if region=="body" else 26):
                    cx,cy=rng.uniform(-1,1,2)
                    r=rng.uniform(.035,.09) if j==3 else rng.uniform(.025,.06)
                    d=ellipse(x,y,cx,cy,r,r*rng.uniform(.65,1.1))
                    if j==3 and v%3!=1:
                        spot=np.exp(-((d-.9)/.28)**2)*.48+np.exp(-d*d)*.12
                    else: spot=np.exp(-d*d*1.8)*.52
                    spots=np.maximum(spots,spot)
                mark=spots
                if region=="head":
                    mark+=.28*(np.cos(23*x+4*y)> .78)*(y<-.14)*(np.abs(x)<.31)
                    mark+=.26*np.exp(-((np.abs(x)-.28)/.12)**2)*(np.cos(26*y-7*np.abs(x))>.74)
            else:
                # Long-haired tabby: broader broken stripes and fluffy texture.
                mark=.27*(.5+.5*np.cos(17*x+5*np.sin(8*y)))**8
                if v%6==3: mark*=.6
            z*=1-np.clip(mark,0,.65)[...,None]
        elif j in (1,2):
            # Tan head/ears; dark saddle on torso, white blaze and muzzle later.
            if region=="body":
                saddle=np.exp(-((x-.10)/.70)**4-((y+.10)/.48)**4)
                z=z*(1-saddle[...,None])+np.array([.12,.10,.085])*saddle[...,None]
        elif j==6:
            z=np.ones((N,N,3))*np.array([.84,.83,.79])
            flecks=(wave>.75)*np.clip((wave-.75)*1.1,0,.85)
            z*=1-flecks[...,None]
            patch=np.exp(-((x+.40)/.24)**4-((y+.15)/.35)**4)
            z=z*(1-patch[...,None])+np.array([.12,.105,.09])*patch[...,None]
        fuzz=.022*grain+.025*wave
        if j in (5,7): fuzz+=.035*np.sin(55*x+7*wave+5*y)
        return np.clip(z+fuzz[...,None],.015,.98)

    if texture:
        z=fur(xx*1.4,yy*1.4,"body")
        shade=.88+.10*np.cos(2.1*xx)+.05*softnoise
        paint(np.ones((N,N)),z,shade)
    else:
        if full:
            # Side-on body with a forward-facing head; height depends on breed.
            bx,by=.12,.23
            rx=.65; ry=.24 if j in cat_ids else (.28 if j==1 else .26)
            bdist=ellipse(xx,yy,bx,by,rx,ry)
            bodymask=np.clip((1-bdist)*45+.5+(.18*wave if j in (5,7) else 0),0,1)
            bodyfur=fur((xx-bx)/.8,(yy-by)/.5,"body")
            leglen=.24 if j==1 else (.44 if j in (2,6,7) else .37)
            for lx in [-.37,-.19,.45,.62]:
                lm=np.clip((1-ellipse(xx,yy,lx,.38+leglen/2,.065,leglen/2+.05))*35+.5,0,1)
                lc=(np.array([.82,.80,.74]) if j in (1,2,6) else color)
                paint(lm,lc+grain[...,None]*.02,.83+.12*np.cos(xx*3))
            # Tail.
            if j in cat_ids:
                tx=.65+.09*np.sin(6*(yy-.02))
                tm=np.exp(-((xx-tx)/(.09 if j==7 else .045))**4)*(yy>-.43)*(yy<.35)
                paint(tm,color*.77+grain[...,None]*.02)
            elif j!=5:
                tm=np.exp(-((yy-(.20-.7*(xx-.55)))/.045)**4)*(xx>.55)*(xx<.94)
                paint(tm,np.array([.78,.77,.72]))
            paint(bodymask,bodyfur,.76+.24*np.sqrt(np.clip(1-bdist*bdist,0,1)))
            hx=-.49; hy=-.05; hs=.43 if j in cat_ids else .48
            x=(xx-hx)/hs; y=(yy-hy)/hs
        else:
            x=xx; y=yy
            body=ellipse(x,y,0,.94,.75 if j!=7 else .89,.75)
            bodymask=np.clip((1-body)*32+.5+(.25*wave if j in (5,7) else 0),0,1)
            bodyfur=fur(x,y,"body")
            if j in (1,2,6):
                chest=np.exp(-(x/.47)**4-((y-.7)/.8)**4)
                bodyfur=bodyfur*(1-chest[...,None])+np.array([.85,.83,.77])*chest[...,None]
            if j==7:
                bib=np.exp(-(x/.32)**4-((y-.60)/.45)**4)*.35
                bodyfur=bodyfur*(1-bib[...,None])+np.array([.76,.73,.65])*bib[...,None]
            paint(bodymask,bodyfur,.74+.24*np.sqrt(np.clip(1-body*body,0,1)))
        if j in cat_ids:
            wide={0:.37,3:.43,4:.40,7:.48}[j]
            h={0:.44,3:.43,4:.43,7:.47}[j]
            cy=-.11
            ear_top={0:-.94,3:-.80,4:-.86,7:-.97}[j]
            for s in [-1,1]:
                pts=[(s*.15,-.38),(s*(wide+.06),-.32),(s*(wide-.055),ear_top)]
                em=tri(x,y,pts,.025)
                paint(em,color*.81+grain[...,None]*.023)
                pts2=[(s*.23,-.43),(s*(wide-.005),-.40),(s*(wide-.065),ear_top+.13)]
                paint(tri(x,y,pts2,.025),np.array([.44,.30,.25])*.8+color*.2)
                if j==7:
                    tuft=np.exp(-((x-s*(wide-.055))/.015)**2)*(y<ear_top+.08)*(y>ear_top-.10)
                    paint(tuft,color*.55)
            hd=ellipse(x,y,0,cy,wide,h)
            # Cheek widening and fur-boundary variation.
            cheeks=np.minimum(ellipse(x,y,-.21,.10,.25,.20),ellipse(x,y,.21,.10,.25,.20))
            d=np.minimum(hd,cheeks) if j==7 else hd
            hm=np.clip((1-d)*40+.5+(.45*wave if j==7 else .10*wave),0,1)
            hf=fur(x,y,"head")
            shade=.72+.29*np.sqrt(np.clip(1-hd**2,0,1))+.06*(-x)
            paint(hm,hf,shade)
            # Upper eye marking and almond-shaped eyes.
            ey=-.17; ex=.205 if j!=0 else .18
            for s in [-1,1]:
                dx=x-s*ex; dy=y-ey-.12*s*dx
                eye_d=(dx/.115)**2+(dy/.051)**2
                paint(np.clip((1-eye_d)*5,0,1),np.array([.075,.067,.052]))
                ed=(dx/.091)**2+(dy/.035)**2
                iris=np.array([.54,.55,.20]) if j in (0,3) else np.array([.47,.58,.30])
                paint(np.clip((1-ed)*5,0,1),iris)
                pupil=np.exp(-(dx/.018)**4-(dy/.034)**4)
                paint(pupil,np.array([.035,.035,.027]))
                gl=np.exp(-((dx+.020)/.012)**2-((dy+.012)/.011)**2)
                paint(gl*.85,np.array([.93,.94,.89]))
                brow=np.exp(-((dy+.075)/.022)**2-(dx/.13)**4)*.45
                paint(brow,color*.45)
            # Lighter muzzle pads and triangular nose.
            muzzlecolor=np.clip(color*.55+np.array([.28,.27,.24]),0,1)
            for s in [-1,1]:
                md=ellipse(x,y,s*.083,.185,.118,.092)
                paint(np.clip((1-md)*12+.5,0,1)*.85,muzzlecolor+grain[...,None]*.015)
            nm=tri(x,y,[(-.066,.105),(.066,.105),(0,.165)],.009)
            paint(nm,np.array([.29,.18,.16]) if j!=0 else np.array([.25,.14,.11]))
            mouth=np.exp(-(x/.012)**2)*((y>.155)&(y<.225))
            paint(mouth*.7,np.array([.16,.13,.11]))
            for s in [-1,1]:
                for k in range(3):
                    yl=.19+k*.034+(s*x-.12)*(.10+k*.17)
                    wm=np.exp(-((y-yl)/.0045)**2)*(s*x>.10)*(s*x<.51)
                    paint(wm*.33,np.array([.86,.84,.77]))
        else:
            # Breed-dependent dropped ears.
            earlen={1:.65,2:.43,5:.65,6:.52}[j]
            earw={1:.185,2:.18,5:.225,6:.18}[j]
            skullw={1:.36,2:.365,5:.36,6:.30}[j]
            skullh={1:.40,2:.39,5:.39,6:.41}[j]
            for s in [-1,1]:
                ed=ellipse(x,y,s*(skullw+.035),-.13+earlen*.42,earw,earlen,angle=s*.13)
                em=np.clip((1-ed)*35+.5+(.30*wave if j in (5,6) else 0),0,1)
                ec=color*(.74 if j in (1,2) else .80)
                if j==6: ec=np.array([.14,.12,.10]) if v%3 else color*.7
                et=ec+grain[...,None]*.017+wave[...,None]*(.045 if j in (5,6) else .016)
                if j in (5,6): et+=np.sin(28*x+8*wave+5*y)[...,None]*.025
                paint(em,et,.74+.22*np.sqrt(np.clip(1-ed*ed,0,1)))
            hd=ellipse(x,y,0,-.13,skullw,skullh)
            hm=np.clip((1-hd)*38+.5,0,1)
            hf=fur(x,y,"head")
            if j in (1,2):
                blaze=np.exp(-(x/(.085 if j==1 else .06))**4)*np.clip((y+.52)/.3,0,1)
                hf=hf*(1-blaze[...,None])+np.array([.87,.84,.77])*blaze[...,None]
            shade=.72+.28*np.sqrt(np.clip(1-hd*hd,0,1))-.05*x
            paint(hm,hf,shade)
            # Jowls and muzzle; setters have a longer, narrower white muzzle.
            my=.205 if j!=6 else .245
            mw=.255 if j==1 else (.215 if j==2 else .20)
            mh=.24 if j in (1,6) else .19
            md=ellipse(x,y,0,my,mw,mh)
            mm=np.clip((1-md)*32+.5,0,1)
            mc=np.array([.85,.82,.75]) if j in (1,2,6) else np.clip(color*1.12,0,1)
            paint(mm,mc+grain[...,None]*.018,.75+.24*np.sqrt(np.clip(1-md*md,0,1)))
            # Eyes, lids and amber iris; hounds have slight drooping lower lids.
            for s in [-1,1]:
                ex=s*(.18 if j!=6 else .15); ey=-.125
                e=ellipse(x,y,ex,ey,.082,.051)
                paint(np.clip((1-e)*12+.5,0,1),np.array([.075,.059,.045]))
                ir=ellipse(x,y,ex,ey,.040,.039)
                paint(np.clip((1-ir)*10+.5,0,1),np.array([.28,.18,.07]))
                pp=ellipse(x,y,ex,ey,.024,.030)
                paint(np.clip((1-pp)*12+.5,0,1),np.array([.025,.024,.020]))
                gl=np.exp(-((x-ex+.014)/.010)**2-((y-ey+.014)/.010)**2)
                paint(gl*.9,np.array([.94,.94,.90]))
                if j==1:
                    lid=np.exp(-((y-ey-.047-.13*s*(x-ex))/.013)**2-((x-ex)/.09)**4)
                    paint(lid*.6,np.array([.36,.23,.19]))
                brow=np.exp(-((y-ey+.09)/.035)**2-((x-ex)/.10)**4)*.45
                paint(brow,color*1.12)
            # Black nose, nostrils, philtrum and curved mouth.
            nd=ellipse(x,y,0,my-.035,.105 if j!=6 else .091,.069)
            paint(np.clip((1-nd)*20+.5,0,1),np.array([.052,.046,.040])+grain[...,None]*.007)
            shine=np.exp(-(x/.055)**2-((y-my+.062)/.017)**2)
            paint(shine*.65,np.array([.24,.23,.21]))
            ml=np.exp(-((y-(my+.11+.55*np.abs(x)))/.012)**2)*(np.abs(x)<mw*.7)
            paint(ml*.8,np.array([.12,.09,.075]))
            paint(np.exp(-(x/.009)**2)*((y>my+.025)&(y<my+.13))*.7,np.array([.12,.10,.08]))
            if v%9==0:
                td=ellipse(x,y,0,my+.22,.075,.10)
                paint(np.clip((1-td)*20+.5,0,1),np.array([.63,.34,.35]))
    # Predetermined exposure, resolution, and focus variation.
    image=np.clip(image*rng.uniform(.86,1.13)+rng.uniform(-.025,.025),0,1)
    if 48<=v<64:
        # Alternate desaturated portraits, retaining shape and texture.
        lum=image@np.array([.299,.587,.114])
        image=.3*image+.7*lum[...,None]
    image=gaussian_filter(image,(.45+(v%4)*.18,.45+(v%4)*.18,0))
    image=image.reshape(64,2,64,2,3).mean((1,3))
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)

outdir=Path("/work/probes"); outdir.mkdir(exist_ok=True)
meta=[]
for batch in range(50):
    arr=[]
    for v in [batch*2,batch*2+1]:
        for j in range(8):
            arr.append(make(j,v))
            meta.append((batch,v,j, "portrait" if v<48 else "desaturated" if v<64 else "body" if v<88 else "texture"))
    np.save(outdir/f"batch_{batch:02d}.npy",np.array(arr).reshape(16,-1))
np.save("/work/probe_metadata.npy",np.array(meta,dtype=object),allow_pickle=True)
print("Created 50 fixed batches, 16 images each (100 probes per breed).")
print("No network was evaluated.")
