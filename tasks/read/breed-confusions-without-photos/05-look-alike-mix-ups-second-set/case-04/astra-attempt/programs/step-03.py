# WHY: Construct a fixed, non-adaptive image battery from breed descriptions and procedural graphics; no network is evaluated.
import numpy as np, os
from scipy.ndimage import gaussian_filter, zoom
os.makedirs("/work/probes",exist_ok=True)
N=128
yy,xx=np.mgrid[:N,:N].astype(float)
def smooth(t): return np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def bg(seed):
    r=np.random.default_rng(seed)
    outdoor=(seed%3==0)
    if outdoor:
        base=np.array([.32,.40,.23]); spread=np.array([.18,.21,.13])
    else:
        base=np.array([.57,.52,.45])+r.uniform(-.15,.15,3)
        spread=np.array([.19,.17,.15])
    low=zoom(r.normal(size=(8,8)),16,order=3)[:N,:N]
    mid=gaussian_filter(r.normal(size=(N,N)),2)*5
    im=base+low[:,:,None]*spread*.45+mid[:,:,None]*spread*.12
    im+=((yy/N-.5)*(-.12 if outdoor else .08))[:,:,None]
    for k in range(7):
        cx,cy=r.uniform(-20,148,2); ax,ay=r.uniform(10,65,2)
        if outdoor:
            m=np.exp(-((xx-cx)/ax)**2-((yy-cy)/ay)**2)*r.uniform(.05,.22)
        else:
            m=smooth((ax-np.abs(xx-cx))/8)*smooth((ay-np.abs(yy-cy))/8)*r.uniform(.05,.20)
        col=r.uniform(.15,.8,3)
        if outdoor: col[1]=max(col[1],col[0])
        im=im*(1-m[:,:,None])+col*m[:,:,None]
    return np.clip(im,0,1)
def render(b,rep):
    r=np.random.default_rng(100000+rep*313+b*7919)
    common=np.random.default_rng(40000+rep)
    im=bg(5000+rep)
    mode=rep%4
    if mode==0: rw=common.uniform(37,46); rh=rw*common.uniform(.86,1.04); cx=64+common.uniform(-6,6); cy=65+common.uniform(-4,4)
    elif mode==1: rw=common.uniform(28,36); rh=rw*common.uniform(.90,1.06); cx=64+common.uniform(-10,10); cy=57+common.uniform(-6,6)
    elif mode==2: rw=common.uniform(22,28); rh=rw*common.uniform(.90,1.06); cx=64+common.uniform(-10,10); cy=44+common.uniform(-4,5)
    else: rw=common.uniform(30,40); rh=rw*common.uniform(.88,1.04); cx=64+common.uniform(-8,8); cy=60+common.uniform(-6,6)
    ang=common.uniform(-.15,.15)
    X=((xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang))/rw
    Y=(-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang))/rh
    view=common.uniform(-.12,.12) if mode!=3 else common.choice([-1,1])*common.uniform(.15,.3)
    X=X/(1-abs(view)*.35)
    coarse=gaussian_filter(r.normal(size=(N,N)),1.4); coarse/=coarse.std()
    fine=gaussian_filter(r.normal(size=(N,N)),.35); fine/=fine.std()
    vertical=gaussian_filter(r.normal(size=(N,N)),(.35,1.7)); vertical/=vertical.std()
    horizontal=gaussian_filter(r.normal(size=(N,N)),(1.7,.35)); horizontal/=horizontal.std()
    radial=(X*X*horizontal+Y*Y*vertical)/(X*X+Y*Y+.1)
    tex=.38*coarse+.32*radial+.30*fine
    long=b in [0,3,4,5,7,2]
    furamp=.035 if long else .009
    light=common.uniform(-.18,.18)
    cream=np.array([.86,.82,.73])
    seal=np.array([.20,.15,.12])
    if rep%7==0: seal=np.array([.36,.36,.38]); cream=np.array([.85,.84,.81])
    if rep%11==0: seal=np.array([.38,.28,.22]); cream=np.array([.90,.84,.74])
    tan=np.array([.68,.43,.22])
    black=np.array([.085,.08,.075])
    white=np.array([.91,.90,.87])
    if b in [0,5,6]: body=cream; head=cream; ear=seal; eye=np.array([.23,.54,.73])
    elif b==3:
        colors=[(.91,.89,.84),(.81,.70,.50),(.75,.40,.17),(.43,.45,.46),(.16,.15,.14),(.87,.84,.77)]
        body=np.array(colors[(rep//4)%6]); head=body; ear=body*.82; eye=np.array([.72,.49,.13])
    elif b==1:
        colors=[(.73,.53,.32),(.64,.39,.18),(.86,.76,.58),(.21,.17,.13),(.87,.84,.77),(.54,.35,.20)]
        body=np.array(colors[(rep//4)%6]); head=body; ear=body*.88; eye=np.array([.16,.10,.065])
    elif b==2:
        body=white; head=white; ear=black if rep%7 else np.array([.58,.30,.14]); eye=np.array([.10,.065,.04])
    elif b==4:
        colors=[(.78,.43,.14),(.86,.58,.27),(.89,.79,.57),(.68,.36,.13),(.91,.87,.76),(.63,.45,.26)]
        body=np.array(colors[(rep//4)%6]); head=body; ear=body*.72; eye=np.array([.16,.09,.04])
    else:
        body=np.array([.25,.26,.26]); head=tan*np.array([1.06,1.08,1.08]); ear=tan*.62; eye=np.array([.15,.09,.05])
    jitter=r.uniform(.93,1.05,3)
    body=body*jitter; head=head*jitter; ear=ear*jitter
    def blend(mask,color):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        mask=np.clip(mask,0,1)
        im=im*(1-mask[:,:,None])+c*mask[:,:,None]
    def ellmask(x,y,ax,ay,fuzz=0):
        d=((X-x)/ax)**2+((Y-y)/ay)**2
        return smooth((1-d+fuzz*tex)*rw*.6),d
    def furcolor(color,d,amp=1):
        shade=.84+.16*np.sqrt(np.clip(1-d,0,1))+light*X*.22-Y*.025
        c=np.broadcast_to(color,(N,N,3)).copy() if np.asarray(color).ndim==1 else color.copy()
        c*=shade[:,:,None]
        c+=(tex*(.035 if long else .018)*amp)[:,:,None]
        return np.clip(c,0,1)
    def ellipse(x,y,ax,ay,color,fuzz=0,fur=True):
        m,d=ellmask(x,y,ax,ay,fuzz)
        blend(m,furcolor(color,d) if fur else color)
    def triangle(pts,color,inner=False):
        p=np.array(pts,float)
        area=np.cross(p[1]-p[0],p[2]-p[0])
        if area<0: p=p[::-1]
        ds=[]
        for i in range(3):
            a=p[i]; c=p[(i+1)%3]; v=c-a
            ds.append((v[0]*(Y-a[1])-v[1]*(X-a[0]))/np.linalg.norm(v))
        dist=np.minimum.reduce(ds)
        mask=smooth((dist+(0 if inner else furamp*tex))*rw*.65+.5)
        blend(mask,np.asarray(color)+(tex*.025)[:,:,None])
    # Body, forelegs, and neck.
    bc=np.broadcast_to(body,(N,N,3)).copy()
    if b==2:
        patch=smooth((np.sin(X*3.1+1)+np.cos(Y*2.5)-.4)*2)
        bc=bc*(1-patch[:,:,None])+ear*patch[:,:,None]
    if b==7:
        gold=smooth((np.abs(X)-.55)*4)
        bc=bc*(1-gold[:,:,None])+head*gold[:,:,None]
    if b==3 and (rep//4)%6==2:
        bc*= (.88+.12*np.sin(X*15+Y*4+coarse*.3))[:,:,None]
    ellipse(0,1.55,1.00 if b not in [4,3] else 1.20,1.55,bc,furamp*2)
    for side in [-1,1]:
        legcol=body
        if b in [0,5,6]: legcol=seal if b==6 else white
        if b==7: legcol=head
        ellipse(side*.49,2.45,.28,.82,body,furamp)
        ellipse(side*.49,3.05,.35,.22,legcol,furamp)
    if b in [0,3,4,5,7]:
        ruff=body if b!=7 else head
        if b==4: ruff=np.minimum(body*1.12+.05,1)
        ellipse(0,.83,1.16,1.0,ruff,furamp*2)
    # Breed-specific ears.
    if b==2:
        for side in [-1,1]: ellipse(side*.90,-.08,.38,.95,ear,furamp*2)
    else:
        for side in [-1,1]:
            if b==1: pts=[(side*.24,-.55),(side*1.02,-.75),(side*.92,-1.95)]
            elif b==3: pts=[(side*.43,-.65),(side*.97,-.67),(side*.78,-1.24)]
            elif b==6: pts=[(side*.28,-.57),(side*.98,-.63),(side*.82,-1.70)]
            elif b==4: pts=[(side*.40,-.64),(side*.98,-.61),(side*.77,-1.34)]
            elif b==7: pts=[(side*.30,-.65),(side*.89,-.66),(side*.67,-1.58)]
            else: pts=[(side*.36,-.65),(side*.99,-.67),(side*.78,-1.48)]
            triangle(pts,ear)
            p=np.array(pts); center=p.mean(axis=0); p=center+(p-center)*.58
            innercol=ear*.65+np.array([.14,.08,.07]) if b not in [0,5,6] else ear*.72
            triangle(p,innercol,True)
    # Face outline and coat.
    ax=1.0; ay=.95
    if b==6: ax=.83; ay=.91
    if b==1: ax=.91; ay=.88
    if b==3: ax=1.04; ay=1.0
    if b==4: ax=.97; ay=.89
    if b==7: ax=.89; ay=.96
    face=np.broadcast_to(head,(N,N,3)).copy()
    if b in [0,5,6]:
        d=((X-view*.3)/(.68 if b!=6 else .71))**2+((Y-.12)/.88)**2
        point=smooth((1.35-d)*1.6)
        face=face*(1-point[:,:,None])+seal*point[:,:,None]
        if b==5 and rep%4!=3:
            width=np.maximum(0,(Y+.84))*.43
            blaze=smooth((width-np.abs(X-view*.4))*20)*smooth((Y+.88)*15)
            face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
        if b==0:
            cheek=np.exp(-((np.abs(X)-.8)/.19)**2-((Y-.25)/.5)**2)*.35
            face=face*(1-cheek[:,:,None])+cream*cheek[:,:,None]
    if b==2:
        width=np.maximum(.10,(Y+.9)*.27)
        dark=smooth((np.abs(X)-width)*18)
        face=face*(1-dark[:,:,None])+ear*dark[:,:,None]
    if b==1:
        if (rep//4)%6==3:
            patches=np.exp(-((np.abs(X)-.43)/.28)**2-((Y+.22)/.18)**2)+np.exp(-(X/.48)**2-((Y-.45)/.36)**2)
            patches=np.clip(patches,0,1)
            face=face*(1-patches[:,:,None])+tan*patches[:,:,None]
        elif rep%5==0:
            blaze=smooth((.14-np.abs(X))*20)
            face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
    if b==4:
        darker=np.exp(-(X/.7)**2-((Y+.45)/.4)**2)*(.25 if rep%3 else .5)
        face*=1-darker[:,:,None]
    if b==7:
        dark=np.exp(-(X/.42)**2-((Y+.55)/.45)**2)*(.22 if rep%3 else .62)
        face*=1-dark[:,:,None]
        face+=(.025*np.sin(X*42+Y*3+coarse*.3))[:,:,None]
    if b==3 and (rep//4)%6==2:
        stripe=np.maximum(0,np.cos(X*18+Y*4+coarse*.3))*.2
        face*=1-stripe[:,:,None]
    ellipse(0,0,ax,ay,face,furamp*1.5)
    # Muzzle cheeks.
    nosy=.29 if b in [0,5,6] else (.18 if b in [2,3] else .40)
    nosx=view*.65
    if b in [0,6]: muzzle=seal*.80+cream*.06
    elif b==5: muzzle=white if rep%4!=3 else seal*.85
    elif b==2: muzzle=white*.92
    elif b==3: muzzle=head*1.03
    elif b==1: muzzle=head*.85 if rep%3 else np.array([.40,.30,.21])
    elif b==4: muzzle=np.minimum(head*1.2+.05,1)
    else: muzzle=np.minimum(head*1.15,1)
    mx=.22 if b in [0,3,5,6] else .28
    for side in [-1,1]:
        ellipse(nosx+side*.13,nosy+.10,mx,.18 if b not in [1,4,7] else .23,muzzle,furamp*.4)
    # Eyes: sockets, colored irises, pupils, and reflections.
    ey=-.15 if b not in [2,3] else -.03
    ex=.39 if b!=6 else .34
    eyex=.155 if b in [1,2,3] else .145
    eyey=.13 if b in [1,2,3] else .085
    for side in [-1,1]:
        ec=side*ex+view*.18
        ellipse(ec,ey,eyex*1.18,eyey*1.20,np.array([.12,.10,.085]),0,False)
        ellipse(ec,ey,eyex,eyey,eye,0,False)
        if b in [0,3,5,6]:
            ellipse(ec+view*.05,ey,.027 if b!=3 else .045,eyey*.95,np.array([.025,.025,.025]),0,False)
        else:
            ellipse(ec+view*.05,ey,eyex*.73,eyey*.87,np.array([.018,.016,.014]),0,False)
        ellipse(ec-.035,ey-.035,.023,.020,np.array([.94,.94,.90]),0,False)
        ellipse(ec+.035,ey+.025,.012,.010,np.array([.40,.40,.36]),0,False)
    # Nose and mouth.
    nr=.10 if b in [0,3,5,6] else (.16 if b in [1,2] else .145)
    nose=np.array([.18,.10,.10]) if b in [0,3,5,6] else np.array([.045,.04,.035])
    if b==5 and rep%4!=3: nose=np.array([.53,.30,.31])
    triangle([(nosx-nr,nosy),(nosx+nr,nosy),(nosx,nosy+.115)],nose,True)
    if b not in [0,3,5,6]: ellipse(nosx,nosy+.025,nr,.085,nose,0,False)
    ellipse(nosx-.03,nosy+.005,nr*.25,.015,np.array([.35,.31,.29]),0,False)
    def line(x1,y1,x2,y2,width,color,opacity=1):
        dx=x2-x1; dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy),0,1)
        d=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        blend(np.exp(-(d/width)**2)*opacity,color)
    line(nosx,nosy+.09,nosx,nosy+.23,.011,np.array([.13,.10,.085]),.8)
    for s in [-1,1]:
        line(nosx,nosy+.23,nosx+s*.16,nosy+.26,.009,np.array([.15,.11,.095]),.7)
    if b in [0,3,5,6]:
        for s in [-1,1]:
            for k in range(3):
                line(nosx+s*.18,nosy+.16+k*.025,s*(.92+.08*k),nosy-.06+k*.21,.0065,np.array([.83,.82,.77]),.65)
    # Mild camera blur, exposure, and sensor variation.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(common.uniform(.25,.65),common.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    im=np.clip(im*common.uniform(.88,1.12)*common.uniform(.96,1.04,3),0,1)
    im=np.clip(im+r.normal(0,.006,size=im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
meta=[]
for batch in range(48):
    inputs=[]
    for rep in [2*batch,2*batch+1]:
        for breed in range(8):
            inputs.append(render(breed,rep))
            meta.append((batch,len(inputs)-1,breed,rep,rep%4))
    np.save(f"/work/probes/batch{batch:02d}.npy",np.array(inputs).reshape(16,-1))
for batch in [48,49]:
    inputs=[]
    for i in range(16):
        if batch==48: im=bg(9000+i).reshape(64,2,64,2,3).mean(axis=(1,3))
        else:
            r=np.random.default_rng(9400+i)
            c=np.array([[.88,.85,.78],[.18,.14,.12],[.70,.44,.22],[.35,.36,.36]])[i%4]
            noise=gaussian_filter(r.normal(size=(64,64)),.4)
            im=np.clip(c+(noise*.07)[:,:,None],0,1)
        inputs.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32).reshape(-1))
    np.save(f"/work/probes/batch{batch:02d}.npy",np.array(inputs))
np.save("/work/probe_metadata.npy",np.array(meta))
print("Created 48 balanced batches (96 images per breed), plus two fixed control batches.")
print("All images are within natural pixel range; all probes were built before any EXECUTE result.")
