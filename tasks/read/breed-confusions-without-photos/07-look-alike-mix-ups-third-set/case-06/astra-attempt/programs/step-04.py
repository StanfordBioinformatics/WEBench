# WHY: Construct fixed, non-adaptive diagnostic inputs from breed descriptions and enumerate maps permitted by the public cycle law.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from itertools import permutations, product
import json

N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
names=["Basset Hound","Beagle","Birman","English Cocker Spaniel",
       "English Setter","Persian","Ragdoll","Siamese"]

def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)

def make_image(j,n):
    rng=np.random.default_rng(58000+n)  # shared scene variation across breeds
    noise=gaussian_filter(rng.normal(size=(N,N)),.65)
    coarse=gaussian_filter(rng.normal(size=(N,N)),5)
    coarse/=coarse.std()
    medium=gaussian_filter(rng.normal(size=(N,N)),1.5)
    medium/=medium.std()
    grain=rng.normal(size=(N,N))
    palettes=np.array([[.33,.42,.24],[.49,.42,.34],[.56,.56,.53],
                       [.24,.31,.37],[.71,.66,.56],[.26,.25,.23],
                       [.48,.58,.64],[.39,.44,.30]])
    bg=palettes[n%len(palettes)]
    im=np.clip(bg[None,None,:]+(.035*coarse+.015*medium)[...,None],0,1)
    im*= (1-.14*((X-.5)**2+(Y-.5)**2))[...,None]
    # Background light and a faint floor transition.
    im=np.clip(im+.07*np.exp(-((X-.23)**2+(Y-.15)**2)/.18)[...,None],0,1)
    im=np.clip(im-.035*smooth((Y-.70)/.15)[...,None],0,1)
    cat=j in [2,5,6,7]
    fluff={0:.012,1:.009,2:.032,3:.045,4:.024,5:.055,6:.04,7:.009}[j]
    coat_noise=.025*medium+.012*grain
    phase=rng.uniform(0,6.28)
    warm=np.array([.70,.48,.27])
    cream=np.array([.84,.80,.70])
    white=np.array([.89,.88,.83])
    seal=np.array([.23,.18,.15])
    blue=np.array([.40,.42,.44])
    black=np.array([.12,.12,.12])
    point=seal if n%3 else blue
    if n%7==0: point=np.array([.48,.34,.23])
    if j==5:
        base=[np.array(c) for c in [[.84,.83,.78],[.57,.58,.58],[.75,.48,.27],
               [.30,.31,.32],[.86,.84,.78],[.63,.52,.41],[.76,.75,.72],[.82,.69,.49]]][n%8]
    elif cat: base=cream.copy()
    elif j==3:
        base=[np.array(c) for c in [[.69,.43,.20],[.19,.16,.13],[.78,.53,.29],
              [.58,.32,.17],[.81,.77,.67],[.15,.15,.16],[.68,.46,.27],[.86,.81,.70]]][n%8]
    elif j==4: base=white.copy()
    else: base=warm.copy()
    shift=rng.uniform(-.045,.045)
    base=np.clip(base+shift,.04,.95)

    def ellipse(cx,cy,rx,ry,color,angle=0,fuzz=0,texture=True,shade=True,alpha=1):
        nonlocal im
        ca,sa=np.cos(angle),np.sin(angle)
        xx=((X-cx)*ca+(Y-cy)*sa)/rx
        yy=(-(X-cx)*sa+(Y-cy)*ca)/ry
        rr=xx*xx+yy*yy
        boundary=1+fuzz*(1.1*medium+.25*grain)
        mask=smooth((boundary-np.sqrt(rr))*N*min(rx,ry)/1.25)*alpha
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        else: c=c.copy()
        if shade:
            z=np.sqrt(np.maximum(0,1-rr))
            sh=np.clip(.73+.25*z-.09*xx-.10*yy,.48,1.08)
            c*=sh[...,None]
        if texture:
            c+=coat_noise[...,None]
            if fuzz>.02:
                ang=np.arctan2(yy,xx)
                hairs=np.sin(ang*85+5*medium+phase)*.012
                c+=hairs[...,None]
        im=im*(1-mask[...,None])+np.clip(c,0,1)*mask[...,None]
        return mask

    def polygon(points,color,texture=True,soft=1):
        nonlocal im
        # Convex-polygon signed edge distances.
        p=np.array(points)
        area=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        sign=1 if area>0 else -1
        dist=np.full((N,N),100.)
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            d=b-a
            s=sign*(d[0]*(Y-a[1])-d[1]*(X-a[0]))/(np.linalg.norm(d)+1e-12)
            dist=np.minimum(dist,s)
        mask=smooth(.5+dist*N/max(soft,.1))
        c=np.broadcast_to(np.asarray(color),(N,N,3)).copy()
        if texture: c+=coat_noise[...,None]
        im=im*(1-mask[...,None])+np.clip(c,0,1)*mask[...,None]

    def line(x1,y1,x2,y2,width,color,alpha=1):
        nonlocal im
        dx=x2-x1; dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        mask=smooth((width-d)*N+0.5)*alpha
        im=im*(1-mask[...,None])+np.asarray(color)[None,None,:]*mask[...,None]

    # Camera layouts are fixed: close head, bust, sitting, side-body.
    layout=n//16
    offx=rng.uniform(-.035,.035); offy=rng.uniform(-.025,.025)
    scale=rng.uniform(.91,1.04)
    if layout==0: cx,cy,rx,ry=.5+offx,.47+offy,.29*scale,.29*scale
    elif layout==1: cx,cy,rx,ry=.5+offx,.40+offy,.235*scale,.235*scale
    elif layout==2: cx,cy,rx,ry=.5+offx,.32+offy,.19*scale,.19*scale
    else: cx,cy,rx,ry=.29+offx,.38+offy,.155*scale,.16*scale
    if j==0: rx*=.90; ry*=1.07
    if j==1: ry*=.93
    if j==3: rx*=.94; ry*=1.06
    if j==4: rx*=.85; ry*=1.06
    if j==5: rx*=1.12; ry*=.95
    if j==7: rx*=.84; ry*=1.02

    # Body, feet and tail.
    if layout<3:
        brx=rx*(1.35 if cat else 1.22)
        bry=.33 if layout<2 else .27
        bcy=cy+ry+bry*.53
        bc=white if j in [0,1,2,4,6] else base
        bodycol=np.broadcast_to(bc,(N,N,3)).copy()
        if j==4:
            spots=(gaussian_filter(rng.normal(size=(N,N)),.7)>.48)
            bodycol[spots]=point*.75
        if j in [0,1]:
            side=smooth((np.abs(X-cx)-brx*.45)/(brx*.25))
            bodycol=bodycol*(1-side[...,None])+warm*side[...,None]
        ellipse(cx,bcy,brx,bry,bodycol,fuzz=fluff)
        if layout==2:
            for s in [-1,1]:
                px=cx+s*rx*.62
                ellipse(px,.79,rx*.35,.16,white if j in [0,1,2,4,6] else base,fuzz=fluff)
                pc=point if j==7 else (white if j in [0,1,2,4,6] else base)
                ellipse(px,.91,rx*.40,.055,pc,fuzz=fluff)
    else:
        by=.64 if j!=0 else .69
        bodyrx=.29; bodyry=.18 if cat else .15
        bcol=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            saddle=smooth((.72-((X-.62)/.25)**2-((Y-by+.05)/.13)**2)*4)
            bcol=bcol*(1-saddle[...,None])+black*saddle[...,None]
        if j==4:
            bcol[:]=white
            spots=gaussian_filter(rng.normal(size=(N,N)),.8)>.38
            bcol[spots]=point*.8
        if j==6:
            patch=smooth((.63-X)*9)
            bcol=bcol*(1-patch[...,None])+white*patch[...,None]
        legtop=by+.05; legbot=.92
        if j==0: legbot=.88
        for px in [.41,.51,.73,.82]:
            lc=white if j in [0,1,2,4,6] else base
            ellipse(px,(legtop+legbot)/2,.034,(legbot-legtop)/2+.03,lc,fuzz=fluff)
            ellipse(px-.012,legbot,.052,.030,point if j==7 else lc,fuzz=fluff)
        tailc=point if cat else base
        for t in np.linspace(0,1,7):
            ellipse(.83+.10*t,by-.01-.15*t,.032,.044,tailc,fuzz=fluff)
        ellipse(.60,by,bodyrx,bodyry,bcol,angle=-.04,fuzz=fluff)
        ellipse(cx+.05,cy+ry,.12,.19,white if j in [0,1,2,4,6] else base,fuzz=fluff)

    # Ears behind head.
    if cat:
        earheight={2:.80,5:.48,6:.79,7:1.12}[j]
        for s in [-1,1]:
            pts=[(cx+s*rx*.35,cy-ry*.60),(cx+s*rx*1.04,cy-ry*.43),
                 (cx+s*rx*.79,cy-ry*(.64+earheight))]
            ec=base if j==5 else point
            polygon(pts,ec,soft=1.8)
            pts2=[(cx+s*rx*.50,cy-ry*.69),(cx+s*rx*.90,cy-ry*.62),
                  (cx+s*rx*.78,cy-ry*(.64+earheight*.78))]
            polygon(pts2,np.clip(ec*.65+np.array([.12,.065,.07]),0,1),soft=1.5)
    else:
        earlen={0:1.26,1:.78,3:1.14,4:1.03}[j]
        for s in [-1,1]:
            ec=base*.67
            if j==4: ec=point*.64
            if j in [0,1] and n%4<2: ec=np.array([.27,.17,.11])
            ellipse(cx+s*rx*.92,cy+ry*.21,rx*.40,ry*earlen,ec,
                    angle=-s*.12,fuzz=fluff*(1.6 if j in [3,4] else 1))

    xx=(X-cx)/rx; yy=(Y-cy)/ry
    face=np.broadcast_to(base,(N,N,3)).copy()
    if cat and j!=5:
        # Pointed masks; Ragdolls include the characteristic white inverted V.
        mask=smooth((1-((xx/.92)**2+((yy-.05)/1.14)**2))*4)
        face=face*(1-mask[...,None])+point*mask[...,None]
        if j==6 and n%4!=3:
            v=smooth(((yy+.55)*.68-np.abs(xx))*9)
            face=face*(1-v[...,None])+white*v[...,None]
        if j==2:
            chin=smooth((yy-.62)*8)
            face=face*(1-chin[...,None])+cream*chin[...,None]
    elif j in [0,1]:
        blaze=smooth((.19+.16*np.maximum(yy,0)-np.abs(xx))*12)
        face=face*(1-blaze[...,None])+white*blaze[...,None]
        if n%3==0:
            crown=smooth((-yy-.38)*9)*smooth((np.abs(xx)-.24)*8)
            face=face*(1-crown[...,None])+black*crown[...,None]
    elif j==4:
        face[:]=white
        patch=smooth((xx-.30)*9)*smooth((.12-yy)*8)
        face=face*(1-patch[...,None])+point*.8*patch[...,None]
        spotfield=gaussian_filter(rng.normal(size=(N,N)),.65)
        spot=spotfield>.49
        face[spot]=point*.8
    elif j==3 and n%8 in [4,7]:
        patch=smooth((np.abs(xx)-.25)*10)
        face=face*(1-patch[...,None])+np.array([.22,.19,.16])*patch[...,None]
    # Soft 3-D face shading and surface fur.
    ellipse(cx,cy,rx,ry,face,fuzz=fluff)

    # Cat cheek ruff, dog muzzle and jowls.
    if cat:
        if j==5:
            for s in [-1,1]:
                ellipse(cx+s*rx*.33,cy+ry*.31,rx*.39,ry*.30,base*1.02,fuzz=fluff*.6)
        else:
            mc=point*1.12 if j==7 else (white if j==6 and n%4!=3 else point*1.12)
            for s in [-1,1]:
                ellipse(cx+s*rx*.20,cy+ry*.43,rx*.29,ry*.23,mc,fuzz=fluff*.5)
    else:
        mc=white if j in [0,1,4] else base*1.13
        for s in [-1,1]:
            ellipse(cx+s*rx*.23,cy+ry*.50,rx*.42,ry*(.37 if j==0 else .30),mc,fuzz=fluff*.45)
        if j==0:
            for s in [-1,1]:
                ellipse(cx+s*rx*.36,cy+ry*.64,rx*.28,ry*.24,white*.84,fuzz=.008)

    # Eyes: compact, non-cartoon eyes with dark lids and highlights.
    ey=-.10 if cat else -.12
    ex=.40 if cat else .43
    ew=.18 if cat else .145
    eh=.13 if cat else .105
    if j==5: ey=.02; ew=.20; eh=.17
    if j==7: eh=.10
    for s in [-1,1]:
        ecx=cx+s*rx*ex; ecy=cy+ry*ey
        ellipse(ecx,ecy,rx*ew*1.20,ry*eh*1.20,[.10,.085,.075],texture=False)
        iris=np.array([.29,.52,.66]) if cat and j!=5 else np.array([.50,.36,.14])
        if not cat: iris=np.array([.27,.18,.09])
        ellipse(ecx,ecy,rx*ew*.85,ry*eh*.83,iris,texture=False)
        ellipse(ecx,ecy,rx*ew*(.24 if cat else .48),ry*eh*.74,[.025,.022,.02],texture=False)
        ellipse(ecx-rx*.035,ecy-ry*.035,rx*.028,ry*.028,[.95,.96,.94],texture=False,shade=False)
        if j==0:
            line(ecx-rx*.17,ecy+ry*.08,ecx+rx*.15,ecy+ry*.12,ry*.025,[.40,.24,.19],.8)

    # Noses and mouth.
    ny=cy+ry*(.27 if j==5 else (.43 if cat else .40))
    nw=rx*(.12 if cat else .24)
    nh=ry*(.09 if cat else .135)
    nc=[.43,.23,.22] if j==5 or (j==6 and n%4!=3) else [.105,.085,.08]
    if cat:
        polygon([(cx-nw,ny-nh*.4),(cx+nw,ny-nh*.4),(cx,ny+nh)],nc,False,1)
    else:
        ellipse(cx,ny,nw,nh,nc,texture=False)
        ellipse(cx-nw*.25,ny-nh*.36,nw*.32,nh*.16,[.36,.33,.31],texture=False,shade=False,alpha=.5)
    my=ny+nh*1.8
    line(cx,ny+nh*.4,cx,my,.004,[.16,.13,.12],.85)
    for s in [-1,1]:
        line(cx,my,cx+s*rx*.22,my+ry*.045,.003,[.20,.16,.14],.7)
    if cat:
        for s in [-1,1]:
            for k in range(3):
                line(cx+s*rx*.24,cy+ry*(.45+.06*k),
                     cx+s*rx*(1.18+.05*k),cy+ry*(.37+.17*k),
                     .0016,[.82,.80,.74],.45)
    # Sensor-like blur, exposure and fine grain; fixed independently of the network.
    exposure=1+rng.uniform(-.12,.12)
    im=np.clip(im*exposure,0,1)
    blur=[.35,.50,.70,.90][n%4]
    im=gaussian_filter(im,(blur,blur,0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    if n%2: im=im[:,::-1]
    return (im*255+.5).astype(np.uint8)

rgb=np.stack([make_image(j,n) for n in range(64) for j in range(8)])
inputs=(rgb.astype(np.float32)/255-.5)/.25
inputs=inputs.transpose(0,3,1,2).copy()
np.save("/work/illustrations_rgb.npy",rgb)
np.save("/work/illustrations.npy",inputs)
np.save("/work/illustration_labels.npy",np.tile(np.arange(8),64))

def legal_maps(q):
    q=tuple(q)
    ans={tuple(q)}
    # All one-pair and two-pair swaps, and all four-cycles.
    for a in range(4):
        for b in range(a+1,4):
            p=list(q); p[a],p[b]=p[b],p[a]; ans.add(tuple(p))
    for p in permutations(range(4)):
        if all(p[p[i]]==i and p[i]!=i for i in range(4)):
            ans.add(tuple(q[p[i]] for i in range(4)))
        seen=set(); i=0
        while i not in seen:
            seen.add(i); i=p[i]
        if len(seen)==4 and i==0:
            ans.add(tuple(q[p[i]] for i in range(4)))
    return sorted(ans)
cats=[2,5,6,7]; dogs=[0,1,3,4]
maps=[]
for cm,dm in product(legal_maps(cats),legal_maps(dogs)):
    f=np.arange(8)
    f[cats]=cm; f[dogs]=dm
    maps.append(f)
maps=np.array(maps)
np.save("/work/fixed_candidate_maps.npy",maps)
json.dump({"names":names,"samples_per_breed":64,
           "order":"variant-major, breed-minor",
           "layouts":["close head","bust","sitting","side body"],
           "nonadaptive":True},open("/work/illustrations_manifest.json","w"))
print("Fixed inputs:",inputs.shape,inputs.dtype,"range",inputs.min(),inputs.max())
print("Prebuilt legal candidate maps:",maps.shape)
print("Illustration mean RGB per breed:")
print(np.round(rgb.reshape(64,8,64,64,3).mean(axis=(0,2,3)),1))
# Save EXECUTE-sized batches now, before observing any outputs.
for b in range(32):
    np.save(f"/work/batch_{b:02d}.npy",inputs[16*b:16*(b+1)])
print("Saved 32 fixed batches of 16 inputs.")
