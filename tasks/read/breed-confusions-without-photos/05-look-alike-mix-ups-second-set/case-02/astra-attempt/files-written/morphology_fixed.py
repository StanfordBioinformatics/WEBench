
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, rotate

N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N

def field(rng, s):
    a=rng.normal(size=(N,N))
    a=gaussian_filter(a,s)
    return a/(a.std()+1e-9)

def portrait(j,k):
    rng=np.random.default_rng(910137+k*1009)
    cat=j in (2,4,5,6)
    n0=field(rng,.45); n1=field(rng,1.2)
    n2=field(rng,3.5); n3=field(rng,12)
    # Shared framing and backgrounds across all eight breeds at each index.
    scene=k%4
    bgpal=np.array([[.33,.40,.23],[.56,.48,.38],[.39,.43,.46],[.70,.67,.58]])
    base=bgpal[scene]+rng.uniform(-.10,.10,3)
    im=np.clip(base[None,None,:]+n3[:,:,None]*.075+n2[:,:,None]*.023,0,1)
    floor=np.array([.36,.39,.22]) if scene==0 else base*.84
    blend=np.clip((Y-.66)*5,0,.6)
    im=im*(1-blend[:,:,None])+floor*blend[:,:,None]
    # Viewing scale: close portraits, medium portraits and small full animals.
    mode=(k//4)%4
    s=[1.0,.83,.66,1.08][mode]*rng.uniform(.94,1.06)
    cx=.5+rng.uniform(-.055,.055)
    cy=[.44,.42,.35,.46][mode]+rng.uniform(-.025,.025)
    yaw=rng.uniform(-.13,.13)
    lx=rng.uniform(-.6,.6); ly=-.55
    # Fur palettes and breed morphology, chosen from breed descriptions only.
    cream=np.array([.81,.76,.65]); white=np.array([.88,.87,.83])
    point=np.array([.24,.18,.15])
    if j==0: # American Bulldog: broad, predominantly white; variable patches.
        coat=white+rng.uniform(-.07,.045)
        patch=np.array([.39,.23,.13]) if k%3 else np.array([.16,.15,.14])
        hw,hh=.245*s,.235*s; er=.10*s; muz=.135*s
        fur=.0018; eye=np.array([.28,.19,.11])
    elif j==1: # American Pit Bull Terrier: varied coat, moderately long muzzle.
        pal=[[.47,.29,.17],[.48,.47,.45],[.27,.23,.20],[.70,.57,.40],
             [.78,.76,.70],[.25,.27,.29],[.54,.34,.20],[.63,.51,.39]]
        coat=np.array(pal[k%8]); patch=white
        hw,hh=.224*s,.238*s; er=.108*s; muz=.111*s
        fur=.0018; eye=np.array([.37,.25,.12])
    elif j==3: # Boxer: fawn/brindle, dark square muzzle, white bib.
        coat=np.array([.59,.36,.18])+rng.uniform(-.09,.08)
        patch=np.array([.17,.13,.105]); hw,hh=.212*s,.25*s
        er=.118*s; muz=.125*s; fur=.0018; eye=np.array([.31,.19,.09])
    elif j==7: # Staffordshire Bull Terrier: broad dark/brindle head, short muzzle.
        pal=[[.13,.125,.12],[.21,.18,.15],[.34,.28,.22],[.22,.25,.27],
             [.52,.32,.18],[.17,.155,.14],[.35,.29,.23],[.79,.77,.71]]
        coat=np.array(pal[k%8]); patch=white
        hw,hh=.255*s,.222*s; er=.085*s; muz=.123*s
        fur=.002; eye=np.array([.37,.24,.11])
    elif j==2: # Birman: long cream coat, dark points, blue eyes, white paws.
        coat=cream+rng.uniform(-.055,.07)
        hw,hh=.222*s,.207*s; er=.115*s; muz=.075*s
        fur=.011; eye=np.array([.20,.46,.67])
        if k%5==1: point=np.array([.39,.39,.39])
        if k%10==3: point=np.array([.48,.32,.20])
    elif j==5: # Ragdoll: long pale coat; common bicolor or mitted point pattern.
        coat=white+rng.uniform(-.07,.025)
        hw,hh=.229*s,.22*s; er=.12*s; muz=.079*s
        fur=.012; eye=np.array([.20,.46,.68])
        point=np.array([.33,.31,.30]) if k%3 else np.array([.31,.22,.17])
    elif j==6: # Siamese: short cream coat, dark mask, large ears, narrow face.
        coat=cream+rng.uniform(-.08,.06)
        hw,hh=.185*s,.21*s; er=.155*s; muz=.066*s
        fur=.0017; eye=np.array([.18,.44,.64])
        if k%5==2: point=np.array([.40,.37,.34])
    else: # Persian: round long-haired head, small ears, flat face, solid coat.
        pal=[[.89,.88,.83],[.81,.79,.72],[.56,.55,.53],[.66,.45,.26],
             [.86,.78,.64],[.38,.37,.35],[.84,.82,.76],[.69,.54,.39]]
        coat=np.array(pal[k%8]); hw,hh=.256*s,.235*s
        er=.085*s; muz=.074*s; fur=.019
        eye=np.array([.65,.39,.13]) if k%5 else np.array([.30,.53,.56])
    if not cat:
        hw*=1.05
        hh*=1.03
        muz*=1.20
    coat=np.clip(coat, .04,.95)
    coatmap=np.broadcast_to(coat,(N,N,3)).copy()
    if j in (3,7) and k%3==1:
        stripes=(np.sin(X*225+Y*90+2*n2)>.42)
        coatmap*=1-.21*stripes[:,:,None]
    if j==4 and k%8 in (3,7):
        stripes=(np.cos(X*110+Y*80+n2)>.55)
        coatmap*=1-.13*stripes[:,:,None]

    def ell(ex,ey,rx,ry,col,rough=0.,shade=True,alpha=1.):
        nonlocal im
        dx=(X-ex)/rx; dy=(Y-ey)/ry
        # A wedge-shaped Siamese skull, broader at the temples than the chin.
        main_head = (abs(ex-cx)<1e-12 and abs(ey-cy)<1e-12
                     and abs(rx-hw)<1e-12 and abs(ry-hh)<1e-12)
        if j==6 and main_head:
            dx=dx/np.clip(.91-.27*dy,.57,1.25)
        rr=dx*dx+dy*dy
        perturb=rough*(.65*n0+.35*n1)/max(rx,ry)
        theta=np.arctan2(dy,dx)
        if rough>.005:
            perturb += rough/max(rx,ry)*(.55*np.sin(theta*43+2*n2)
                                         +.25*np.sin(theta*79+n1))
        mask=np.clip((1+perturb-rr)*N*min(rx,ry)*.55+.5,0,1)*alpha
        cc=np.asarray(col)
        if cc.ndim==1: cc=np.broadcast_to(cc,(N,N,3))
        if shade:
            z=np.sqrt(np.maximum(0,1-np.minimum(rr,1)))
            light=np.clip(.69+.30*z+.15*lx*dx+.11*ly*dy,.40,1.10)
            tex=.018*n0+.012*n1
            if rough>.005:
                # Radial strands have a fixed amplitude, not a fitted one.
                tex += .022*n2 + .035*np.sin(theta*67-9*np.sqrt(rr)+1.4*n2)
                tex += .018*np.sin(theta*113-15*np.sqrt(rr)+n1)
            cc=np.clip(cc*light[:,:,None]+tex[:,:,None],0,1)
        im=im*(1-mask[:,:,None])+cc*mask[:,:,None]

    def poly(verts,col,shade=.0):
        nonlocal im
        inside=np.ones((N,N),bool)
        # Convex polygon, accepting either winding.
        crosses=[]
        for a,b in zip(verts,verts[1:]+verts[:1]):
            crosses.append((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))
        cross=np.stack(crosses)
        mask=(np.all(cross>=0,axis=0)|np.all(cross<=0,axis=0)).astype(float)
        mask=gaussian_filter(mask,.55)
        cc=np.asarray(col)
        if cc.ndim==1: cc=np.broadcast_to(cc,(N,N,3))
        cc=np.clip(cc+(shade*n1)[:,:,None],0,1)
        im=im*(1-mask[:,:,None])+cc*mask[:,:,None]

    # Torso, paws and bib. In close views these naturally extend off the image.
    bodyy=cy+hh*1.9
    bw=hw*(1.03 if cat else 1.13)
    bh=hh*(1.45 if cat else 1.65)
    ell(cx-yaw*.1,bodyy,bw,bh,coatmap,fur)
    if mode==2:
        py=bodyy+bh*.73
        for sign in [-1,1]:
            ell(cx+sign*bw*.52,py,bw*.25,bh*.40,
                white if j in (0,2,5) else coat,fur)
    if j in (0,1,3,5,7) or (j==2):
        bib=white if j!=2 else cream
        if j!=1 or k%3!=2:
            ell(cx,bodyy-.035*s,bw*.49,bh*.68,bib,fur)

    # Long fur creates a ruff outside the skull.
    if j in (2,4,5):
        ell(cx,cy+hh*.18,hw*1.18,hh*1.17,coat,fur*1.2)

    # Ears behind head.
    for sign in [-1,1]:
        ex=cx+sign*hw*.72
        if cat:
            tip=(cx+sign*hw*.82,cy-hh*.72-er)
            verts=[(cx+sign*hw*.31,cy-hh*.62),
                   tip,(cx+sign*hw*1.02,cy-hh*.37)]
            ec=point if j in (2,5,6) else coat*.88
            poly(verts,ec,.018)
            inner=[(cx+sign*hw*.51,cy-hh*.68),
                   (tip[0],tip[1]+er*.21),
                   (cx+sign*hw*.88,cy-hh*.48)]
            poly(inner,np.asarray(ec)*.76+np.array([.08,.035,.035]),.013)
        elif j in (0,3):
            ec=patch if j==0 and k%2 else coat*.72
            verts=[(cx+sign*hw*.56,cy-hh*.72),
                   (cx+sign*hw*1.14,cy-hh*.72+er*.22),
                   (cx+sign*hw*1.05,cy-hh*.19),
                   (cx+sign*hw*.75,cy-hh*.36)]
            poly(verts,ec,.022)
        else:
            verts=[(cx+sign*hw*.55,cy-hh*.68),
                   (cx+sign*hw*.88,cy-hh*.75-er*.55),
                   (cx+sign*hw*1.03,cy-hh*.55),
                   (cx+sign*hw*.78,cy-hh*.39)]
            poly(verts,coat*.73,.02)

    # Head with breed-specific masks.
    headcol=coatmap.copy()
    hx=(X-cx)/hw; hy=(Y-cy)/hh
    if j in (2,5,6):
        mask=np.exp(-((hx/.84)**2+((hy+.02)/.92)**2)*1.7)
        if j==6: mask=np.clip(mask*2.4,0,1)
        else: mask=np.clip(mask*1.55,0,1)
        headcol=headcol*(1-mask[:,:,None])+point*mask[:,:,None]
        if j==5 and k%5 in (0,1,2):
            # Characteristic inverted white V of a bicolor Ragdoll.
            v=np.clip((.16+.58*np.clip(hy+.32,0,1.3)-np.abs(hx))*24,0,1)
            v*=np.clip((hy+.64)*14,0,1)
            headcol=headcol*(1-v[:,:,None])+white*v[:,:,None]
    elif j==0:
        if k%5!=0:
            patchmask=np.exp(-(((hx-(-.60 if k%2 else .60))/.48)**2+
                               ((hy+.20)/.74)**2)*1.4)
            headcol=headcol*(1-patchmask[:,:,None])+patch*patchmask[:,:,None]
    elif j in (1,7):
        if k%3!=2:
            blaze=np.exp(-(hx/(.20 if j==1 else .12))**2*1.8)
            blaze*=np.clip(hy+.9,0,1)
            headcol=headcol*(1-blaze[:,:,None])+white*blaze[:,:,None]
    elif j==3:
        dark=np.exp(-((hx/.73)**2+((hy-.47)/.57)**2)*1.4)
        headcol=headcol*(1-dark[:,:,None])+patch*dark[:,:,None]
        if k%3==0:
            blaze=np.exp(-(hx/.14)**2*2)*np.clip(.6-hy,0,.8)
            headcol=headcol*(1-blaze[:,:,None])+white*blaze[:,:,None]
    ell(cx,cy,hw,hh,headcol,fur)

    # Cheeks and muzzle retain three-dimensional shading.
    nose_y=cy+hh*(.34 if cat else .41)
    if j==4: nose_y=cy+hh*.15
    if cat:
        muzzlecol=coat*.91
        if j in (2,6): muzzlecol=point*1.25+.025
        if j==5 and k%5 in (3,4): muzzlecol=point*1.25+.025
        for sign in [-1,1]:
            ell(cx+sign*muz*.42,nose_y+hh*.10,muz*.70,hh*.23,muzzlecol,fur*.4)
    else:
        mc=white*.93 if j==0 else coat*.95
        if j==3: mc=np.array([.17,.135,.115])
        if j in (1,7) and k%3!=2: mc=white*.9
        for sign in [-1,1]:
            ell(cx+sign*muz*.44,nose_y+hh*.10,muz*.69,hh*.31,mc,fur*.4)
        # Lower lip/jowl.
        ell(cx,nose_y+hh*.32,muz*.59,hh*.105,np.array([.13,.11,.10]),.001)
        ell(cx,nose_y+hh*.38,muz*.66,hh*.09,mc*.85,.001)

    # Eye sockets, irises, pupils and catchlights.
    ey=cy-hh*(.13 if j!=4 else .14)
    exdist=hw*(.48 if cat else .52)
    for sign in [-1,1]:
        ex=cx+sign*exdist+yaw*.06
        ew=hw*(.18 if cat else .125)
        eh=hh*(.115 if cat else .080)
        if j==4: ew=hw*.19; eh=hh*.15
        ell(ex,ey,ew*1.17,eh*1.22,np.array([.13,.11,.105]),0,False)
        ell(ex,ey,ew,eh,eye,0,False)
        ell(ex+yaw*.025,ey,ew*(.25 if cat else .50),eh*.90,
            np.array([.025,.025,.023]),0,False)
        ell(ex-ew*.20,ey-eh*.30,ew*.17,eh*.20,np.array([.89,.91,.90]),0,False)
        # Eyelid/brow shading for broad-headed dogs.
        if not cat:
            ell(ex,ey-eh*1.6,ew*1.4,eh*.42,coat*.75,0,True)

    # Nose.
    nw=muz*(.40 if cat else .50); nh=hh*(.065 if cat else .105)
    nosecol=np.array([.18,.12,.115]) if cat else np.array([.075,.065,.06])
    if j in (4,5) and (j==4 or k%5 in (0,1,2)):
        nosecol=np.array([.56,.32,.32])
    ell(cx,nose_y,nw,nh,nosecol,.0005,True)
    for sign in [-1,1]:
        if not cat:
            ell(cx+sign*nw*.48,nose_y+nh*.15,nw*.20,nh*.29,
                np.array([.025,.023,.021]),0,False)
    ell(cx-nw*.15,nose_y-nh*.35,nw*.40,nh*.12,nosecol+.12,0,False)

    # A fixed open-mouth variant for dogs, with shaded lower jaw and tongue.
    if not cat and k%2==0:
        ell(cx,nose_y+hh*.36,muz*.68,hh*.18,np.array([.10,.075,.07]),0,True)
        ell(cx,nose_y+hh*.43,muz*.30,hh*.16,np.array([.61,.32,.34]),0,True)

    # Short mouth line and subtle whisker lines (not a cartoon outline).
    mouthy=nose_y+hh*(.20 if cat else .27)
    line=(np.abs(Y-(mouthy+.06*hh*((X-cx)/max(muz,.01))**2))<.003*s)
    line&=(np.abs(X-cx)<muz*.63)
    im[line]=im[line]*.57
    if cat:
        for sign in [-1,1]:
            for q in range(3):
                yy=nose_y+hh*(.16+.085*q)
                target=yy+(X-cx-sign*muz*.5)*sign*(q-1)*.14
                mask=(np.abs(Y-target)<.0011*s)&(sign*(X-cx)>muz*.52)&(sign*(X-cx)<hw*1.18)
                im[mask]=im[mask]*.60+np.array([.76,.75,.70])*.40

    # Mild camera-like softness, roll, exposure and sensor noise.
    im=gaussian_filter(im,(.50,.50,0))
    angle=rng.uniform(-9,9)
    im=rotate(im,angle,reshape=False,order=1,mode="nearest")
    im=np.clip(im*rng.uniform(.87,1.13)+rng.normal(0,.005,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return np.transpose(im,(2,0,1)).astype(np.float32)
