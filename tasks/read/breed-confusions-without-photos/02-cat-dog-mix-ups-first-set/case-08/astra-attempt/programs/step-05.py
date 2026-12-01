# WHY: Construct a fixed, world-knowledge-based probe bank without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
P=Path("/work/probes"); P.mkdir(exist_ok=True)
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N; yy=(yy+.5)/N
cats={2,5,6,7}
def field(rng, size=12, sy=2, sx=2):
    z=zoom(rng.normal(size=(size,size)),N/size,order=1)[:N,:N]
    z=gaussian_filter(z,(sy,sx))
    return z/(z.std()+1e-8)
def scene(rng, outdoor):
    a=field(rng,8,3,3)
    b=field(rng,32,0.7,0.7)
    if outdoor:
        ground=np.array([.34,.40,.23])+rng.normal(0,.04,3)
        sky=np.array([.60,.66,.66])+rng.normal(0,.04,3)
        horizon=rng.uniform(.15,.48)
        mask=1/(1+np.exp(-(yy-horizon)*28))
        im=sky[None,None,:]*(1-mask[:,:,None])+ground[None,None,:]*mask[:,:,None]
        im+=a[:,:,None]*np.array([.055,.065,.035])
        im+=b[:,:,None]*.028
        for _ in range(3):
            cx=rng.uniform(-.2,1.2)
            trunk=np.exp(-((xx-cx)/rng.uniform(.015,.055))**2)*(1-mask*.65)
            im=im*(1-.3*trunk[:,:,None])
    else:
        wall=np.array([.65,.61,.55])+rng.normal(0,.10,3)
        sofa=np.array([.40,.37,.34])+rng.normal(0,.12,3)
        line=rng.uniform(.42,.8)
        mask=1/(1+np.exp(-(yy-line)*35))
        im=wall[None,None,:]*(1-mask[:,:,None])+sofa[None,None,:]*mask[:,:,None]
        im+=a[:,:,None]*.045+b[:,:,None]*.018
        fold=np.sin(xx*rng.uniform(12,30)+a*.3)*mask
        im+=fold[:,:,None]*.024
    return np.clip(im,.025,.97)
def animal(j,k):
    rng=np.random.default_rng(754001+k*941)
    portrait=k<32
    texture=k>=48
    outdoor=(j not in cats) if 16<=k<32 or 48<=k else bool(k%2) if k>=32 else False
    im=scene(rng,outdoor)
    coarse=field(rng,24,1.2,1.2)
    fine=field(rng,64,.45,.45)
    strands=gaussian_filter(rng.normal(size=(N,N)),(1.8,.4))
    strands/=strands.std()
    light=rng.uniform(.87,1.12)
    warm=rng.uniform(-.035,.035)
    cream=np.array([.81,.77,.65])+rng.normal(0,.045,3)
    white=np.array([.88,.86,.80])+rng.normal(0,.025,3)
    tan=np.array([.53,.32,.15])+rng.normal(0,.055,3)
    dark=np.array([.18,.13,.10])+rng.normal(0,.025,3)
    if j==3:
        choices=[np.array([.66,.43,.19]),np.array([.25,.16,.11]),
                 np.array([.11,.105,.10]),np.array([.72,.54,.32])]
        base=choices[k%4]+rng.normal(0,.035,3)
    elif j==5:
        choices=[np.array([.65,.65,.63]),np.array([.87,.84,.76]),
                 np.array([.66,.46,.26]),np.array([.39,.38,.38])]
        base=choices[k%4]+rng.normal(0,.035,3)
    else:
        base=cream if j in cats else white
    if texture:
        # Breed coat palettes and patch sizes, without any anatomy.
        z=field(rng,5 if j in [0,1,2,6,7] else 18,2,2)
        t=1/(1+np.exp(-z*3))
        if j in [0,1]:
            coat=white[None,None,:]*(1-t[:,:,None])+tan[None,None,:]*t[:,:,None]
            mask=1/(1+np.exp(-(field(rng,5,2,2)-.6)*8))
            coat=coat*(1-mask[:,:,None])+dark[None,None,:]*mask[:,:,None]
        elif j==4:
            mask=1/(1+np.exp(-(z-1.0)*8))
            coat=white[None,None,:]*(1-mask[:,:,None])+dark[None,None,:]*mask[:,:,None]
        elif j in [2,6,7]:
            amount=.35 if j==6 else .6
            mask=np.clip((t-.45)*2*amount,0,1)
            coat=base[None,None,:]*(1-mask[:,:,None])+dark[None,None,:]*mask[:,:,None]
        else:
            coat=np.broadcast_to(base,(N,N,3)).copy()
        coat=coat*(1+.07*coarse[:,:,None]+.035*strands[:,:,None])
        mask=np.clip(1-(((xx-.5)/.58)**2+((yy-.55)/.62)**2),0,1)
        im=im*(1-mask[:,:,None])+coat*mask[:,:,None]
    else:
        angle=rng.uniform(-.13,.13)
        cx=.5+rng.uniform(-.045,.045)
        cy=(.405 if portrait else .29)+rng.uniform(-.025,.025)
        rx=(.225 if portrait else .145)*rng.uniform(.88,1.1)
        ry=rx*({0:1.1,1:1.04,2:.96,3:1.10,4:1.12,5:.88,6:.98,7:1.06}[j])
        if j==5: rx*=1.12
        if j==7: rx*=.87
        X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/rx
        Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/ry
        fur=.045 if j in [2,5,6] else .03 if j in [3,4] else .012
        hair=.035*strands+.028*coarse+.009*fine
        def put(mask,color,shade=1.,hairscale=1):
            nonlocal im
            color=np.asarray(color)
            if color.ndim==1: color=np.broadcast_to(color,(N,N,3))
            shade=np.asarray(shade)
            if shade.ndim==0: shade=np.full((N,N),shade)
            col=color*np.clip(shade[:,:,None]+hair[:,:,None]*hairscale,.4,1.4)
            m=np.clip(mask,0,1)[:,:,None]
            im=im*(1-m)+col*m
        def ellipse(cx0,cy0,rx0,ry0):
            e=((X-cx0)/rx0)**2+((Y-cy0)/ry0)**2
            return np.clip((1-e+fur*coarse)*45,0,1)
        # Chest and body.
        bodymask=ellipse(0,2.15,1.18 if j in [2,5,6] else .96,1.9)
        bodycolor=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            bodycolor[:]=white
            blackpatch=np.clip((np.abs(X)-.43)*2,0,1)
            bodycolor=bodycolor*(1-blackpatch[:,:,None])+dark*blackpatch[:,:,None]
        if j==4:
            spots=1/(1+np.exp(-(field(rng,42,.3,.3)-1.15)*10))
            bodycolor=bodycolor*(1-spots[:,:,None])+dark*spots[:,:,None]
        put(bodymask,bodycolor,1-.10*np.minimum(X*X/3,1)-.04*np.maximum(Y-2,0),1.4)
        if not portrait:
            for side in [-1,1]:
                pawcol=white if j in [0,1,2,4,6] else base if j in [3,5] else dark
                put(ellipse(side*.55,3.35,.33,.8),pawcol,.92,1)
        # Ears behind the face.
        if j in cats:
            for side in [-1,1]:
                ex=side*(.73 if j!=7 else .8)
                earheight=1.05 if j==7 else .65 if j==5 else .85
                bottom=-.40
                top=bottom-earheight
                t=np.clip((Y-top)/earheight,0,1)
                center=ex+side*.18*(1-t)
                width=.05+.4*t
                mask=np.clip((width-np.abs(X-center))*55,0,1)
                mask*=np.clip((Y-top)*60,0,1)*np.clip((bottom-Y)*60,0,1)
                earcol=base if j==5 else dark*.9
                put(mask,earcol,.9+.1*t,1.3)
                inner=np.clip((width*.56-np.abs(X-center))*45,0,1)
                inner*=np.clip((Y-top-.13)*35,0,1)*np.clip((bottom-.12-Y)*35,0,1)
                put(inner,earcol*.6+np.array([.30,.18,.18])*.4,.9,.6)
        else:
            length={0:1.40,1:.95,3:1.25,4:.95}[j]
            for side in [-1,1]:
                mask=ellipse(side*.98,.25,.40,length)
                earcol=tan if j in [0,1] else base if j==3 else dark
                eshade=.74+.13*np.cos(Y*3)+.07*coarse
                put(mask,earcol,eshade,2 if j==3 else .7)
        # Main face and its coat pattern.
        facemask=ellipse(0,0,1,1)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            face[:]=tan
            blaze_width=.10+.22*np.clip(Y+.35,0,1.5)
            blaze=1/(1+np.exp(np.clip((np.abs(X)-blaze_width)*35,-50,50)))
            face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
            cap=np.clip((-Y-.55)*1.8,0,.55)
            face=face*(1-cap[:,:,None])+dark*cap[:,:,None]
        elif j in [2,6,7]:
            mask=np.exp(-((X/.86)**4+((Y+.10)/1.0)**4))
            mask=np.clip(mask*1.25,0,1)
            face=face*(1-mask[:,:,None])+dark*mask[:,:,None]
            if j==6 and k%4!=0:
                # Typical Ragdoll bicolor inverted-V facial marking.
                width=np.clip((Y+.60)*.62,0,.75)
                blaze=1/(1+np.exp(np.clip((np.abs(X)-width)*40,-50,50)))
                face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
        elif j==4:
            spots=1/(1+np.exp(-(field(rng,36,.5,.5)-.95)*9))
            face=face*(1-.65*spots[:,:,None])+dark*.65*spots[:,:,None]
            patch=np.clip((np.abs(X)-.52)*3,0,.85)
            face=face*(1-patch[:,:,None])+dark*patch[:,:,None]
        shade=1-.16*X*X-.10*Y*Y+.06*(-X)
        put(facemask,face,shade,1.7 if j in [2,3,5,6] else .8)
        # Soft eye sockets.
        for side in [-1,1]:
            socket=ellipse(side*.43,-.12,.28,.20)*.22
            put(socket,np.array([.08,.07,.065]),1,0)
        if j not in cats:
            muzzlecol=white if j in [0,1,4] else base*1.05
            put(ellipse(0,.46,.52,.40),muzzlecol,.97-.12*X*X,.7)
        else:
            muzzlecol=base if j==5 else white if j==6 and k%4 else dark*1.35
            put(ellipse(-.16,.39,.28,.22),muzzlecol,.95,1)
            put(ellipse(.16,.39,.28,.22),muzzlecol,.95,1)
        # Eyes: dark rims, colored irises, pupils, small highlights.
        for side in [-1,1]:
            ex=side*.43; ey=-.14 if j!=5 else -.08
            ew=.175 if j in cats else .135
            eh=.105 if j in cats else .105
            put(ellipse(ex,ey,ew,eh),np.array([.025,.021,.018]),1,0)
            iris=np.array([.29,.48,.61]) if j in [2,6,7] else np.array([.50,.34,.11]) if j==5 else np.array([.24,.14,.07])
            put(ellipse(ex,ey+.007,ew*.62,eh*.86),iris,1,0)
            put(ellipse(ex,ey,ew*(.18 if j in cats else .36),eh*.82),np.array([.015,.014,.015]),1,0)
            put(ellipse(ex-.025,ey-.025,.025,.024),np.array([.88,.88,.85]),1,0)
        # Nose and mouth, with subtle shading rather than cartoon outlines.
        ny=.34 if j in cats else .43
        if j in cats:
            nosecol=np.array([.23,.15,.14]) if j!=5 else np.array([.44,.25,.23])
            triangle=np.clip((.15*(1-(Y-ny)/.16)-np.abs(X))*70,0,1)
            triangle*=np.clip((Y-ny)*70,0,1)*np.clip((ny+.16-Y)*70,0,1)
            put(triangle,nosecol,1,0)
        else:
            put(ellipse(0,ny,.255,.17),np.array([.035,.030,.028]),1,0)
            put(ellipse(-.07,ny-.05,.08,.025),np.array([.15,.14,.13]),1,0)
        mouth=np.exp(-(X/.015)**2)*np.clip((Y-ny-.12)*20,0,1)*np.clip((ny+.33-Y)*20,0,1)
        put(mouth*.5,np.array([.07,.06,.05]),1,0)
        if j in cats:
            for side in [-1,1]:
                for slope in [-.12,0,.12]:
                    line=np.exp(-((Y-(.51+slope*(np.abs(X)-.25)))/.006)**2)
                    line*=np.clip((np.abs(X)-.28)*8,0,1)*np.clip((1.3-np.abs(X))*5,0,1)
                    put(line*.24,np.array([.86,.84,.77]),1,0)
    im=im*light+np.array([warm,0,-warm])
    im+=rng.normal(0,.006,im.shape)
    im=gaussian_filter(im,(rng.uniform(.15,.65),rng.uniform(.15,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return np.clip(im,0,1)
metadata=[]
for batch in range(32):
    ims=[]
    for k in [2*batch,2*batch+1]:
        for j in range(8):
            im=animal(j,k)
            ims.append(((im.transpose(2,0,1)-.5)*4).astype(np.float32).reshape(-1))
            metadata.append((batch,j,k))
    np.save(P/f"batch{batch:02d}.npy",np.stack(ims))
# Background-only controls, independently fixed in advance.
for b in range(2):
    ims=[]
    for k in range(8):
        for outdoor in [False,True]:
            rng=np.random.default_rng(61000+100*b+k)
            im=scene(rng,outdoor)
            if b: im=.5+.60*(im-.5)
            im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
            ims.append(((im.transpose(2,0,1)-.5)*4).astype(np.float32).reshape(-1))
    np.save(P/f"background{b}.npy",np.stack(ims))
np.save("/work/probe_metadata.npy",np.array(metadata))
print("Created 32 fixed batches: 512 animal/coat probes, plus 32 background controls.")
print("Batches 00–07: indoor portraits; 08–15: species-typical backgrounds;")
print("16–23: smaller/full-body views; 24–31: coat textures.")
print("Each animal batch has two samples per listed breed, in breed-index order.")
