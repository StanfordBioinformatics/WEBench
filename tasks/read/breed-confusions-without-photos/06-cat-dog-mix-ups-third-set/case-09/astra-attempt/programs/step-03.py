# WHY: Construct fixed, weight-independent visual probes from general breed knowledge, for EXECUTE-only evaluation and comparison of the already enumerated maps.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, rotate
from pathlib import Path
P=Path('/work')
N=128
Y,X=np.mgrid[:N,:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
names=['Birman','Chihuahua','Japanese Chin','Persian','Pomeranian','Ragdoll','Siamese','Yorkshire Terrier']

def noise(rng,s):
    a=gaussian_filter(rng.normal(size=(N,N)),s)
    return a/(a.std()+1e-8)

def render(breed,k):
    # Common framing and background across breeds for each k.
    rg=np.random.default_rng(426100+k)
    rr=np.random.default_rng(810000+997*k+breed)
    coarse=noise(rg,9); medium=noise(rg,2.5); fine=noise(rr,.5)
    fiber=noise(rr,(2.8,.45)); hair=noise(rr,(4.5,.55))
    mode=k//24  # portraits, seated animals, close face crops, coat/shape variants
    outdoors=(k%4==0)
    if outdoors:
        base=np.array([.30,.40,.20])+rg.uniform(-.08,.08,3)
        img=base+(.055*coarse+.045*medium)[...,None]
        img+=np.clip(.4-Y,0,1)[...,None]*np.array([.24,.28,.30])
    else:
        base=np.array([[.56,.49,.41],[.64,.64,.62],[.35,.39,.43],[.75,.67,.55]][k%4])
        img=base+(.06*coarse+.015*medium)[...,None]
        horizon=rg.uniform(.48,.75)
        img-=np.clip((Y-horizon)*4,0,1)[...,None]*np.array([.11,.12,.11])
        # Blurred furniture-like rectangles, independent of breed.
        for q in range(3):
            xx,yy=rg.uniform(-.1,1.1,2)
            rx,ry=rg.uniform(.1,.4,2)
            a=np.clip((1-((X-xx)/rx)**8-((Y-yy)/ry)**8)*8,0,1)
            a=gaussian_filter(a,3)*rg.uniform(.08,.28)
            img=img*(1-a[...,None])+rg.uniform(.15,.85,3)*a[...,None]
    bg=img.copy()
    cx=.5+rg.uniform(-.065,.065)
    if mode==0: cy=.40+rg.uniform(-.035,.035); rx=rg.uniform(.22,.27); ry=rx*1.02
    elif mode==1: cy=.35+rg.uniform(-.025,.025); rx=rg.uniform(.155,.205); ry=rx*1.02
    elif mode==2: cy=.47+rg.uniform(-.03,.03); rx=rg.uniform(.29,.37); ry=rx*.98
    else: cy=.40+rg.uniform(-.04,.04); rx=rg.uniform(.20,.29); ry=rx
    cat=breed in [0,3,5,6]
    long=breed in [0,2,3,4,5,7]
    cream=np.array([.86,.80,.67])
    dark=np.array([.20,.16,.14])
    white=np.array([.89,.88,.83])
    orange=np.array([.71,.43,.18])
    tan=np.array([.66,.43,.24])
    black=np.array([.10,.095,.095])
    bluegray=np.array([.37,.40,.43])
    vv=rr.uniform(-.06,.06)
    if breed in [0,5,6]:
        cream=cream+vv
        dark=np.array([[.18,.14,.12],[.34,.29,.27],[.30,.32,.34],[.45,.38,.32]][k%4])+vv
        body=cream; head=cream
    elif breed==3:
        body=np.array([[.88,.86,.79],[.77,.77,.75],[.61,.62,.61],[.86,.72,.51],
                       [.91,.89,.84],[.42,.44,.45],[.79,.53,.28],[.88,.86,.83]][k%8])+vv
        head=body
    elif breed==1:
        body=np.array([[.71,.49,.28],[.85,.72,.51],[.18,.14,.12],[.70,.53,.35],
                       [.84,.79,.68],[.53,.35,.23],[.75,.62,.43],[.30,.25,.20]][k%8])+vv
        head=body
    elif breed==2: body=white; head=black+vv
    elif breed==4:
        body=np.array([[.77,.48,.20],[.85,.66,.37],[.80,.51,.22],[.90,.83,.66],
                       [.68,.36,.13],[.81,.61,.34],[.84,.56,.27],[.88,.79,.57]][k%8])+vv
        head=body
    else: body=bluegray+vv; head=tan+vv
    if breed==6: rx*=.88; ry*=1.06
    if breed==3: rx*=1.08; ry*=.93
    if breed==4: rx*=1.07
    if breed==2: rx*=1.06; ry*=.90
    # Layer compositor: soft fur boundaries, directional texture and ellipsoidal shading.
    def ell(x,y,ax,ay,color,furry=0.,angle=0.,opacity=1.,tex=.025,shade=True):
        nonlocal img
        cs=np.cos(angle); sn=np.sin(angle)
        u=((X-x)*cs+(Y-y)*sn)/ax
        v=(-(X-x)*sn+(Y-y)*cs)/ay
        d=np.sqrt(u*u+v*v)
        theta=np.arctan2(v,u)
        fringe=furry*(.55*np.sin(theta*49+2*medium)+.25*fine+.25*medium)
        alpha=np.clip((1-d+fringe)*N*min(ax,ay)+.5,0,1)*opacity
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade:
            zz=np.sqrt(np.maximum(0,1-np.minimum(d,1)**2))
            light=.70+.28*zz-.10*u-.15*v
        else: light=np.ones((N,N))
        texture=tex*(.45*fine+.40*fiber+.25*medium)
        if furry: texture+=tex*.4*hair
        c=c*light[...,None]+texture[...,None]
        img=img*(1-alpha[...,None])+c*alpha[...,None]
    def poly(points,col,soft=.005):
        nonlocal img
        pts=np.array(points); area=0
        for i in range(len(pts)):
            a,b=pts[i],pts[(i+1)%len(pts)]; area+=a[0]*b[1]-a[1]*b[0]
        sg=1 if area>0 else -1
        ds=[]
        for i in range(len(pts)):
            a,b=pts[i],pts[(i+1)%len(pts)]
            ds.append(sg*((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/(np.linalg.norm(b-a)+1e-9))
        a=np.clip(np.minimum.reduce(ds)/soft+.5,0,1)
        c=np.array(col)[None,None,:]+(.02*fine+.015*hair)[...,None]
        img=img*(1-a[...,None])+c*a[...,None]
    def line(x1,y1,x2,y2,col,width=.003,opacity=1):
        nonlocal img
        dx=x2-x1; dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        dist=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        a=np.clip((width-dist)*N+.5,0,1)*opacity
        img=img*(1-a[...,None])+np.array(col)[None,None,:]*a[...,None]
    # Shadow, torso, legs and tail.
    ell(cx,.91,rx*1.4,.07,[.09,.09,.08],opacity=.28,shade=False,tex=0)
    by=cy+ry*1.45; brx=rx*(1.0 if cat else 1.1); bry=ry*1.5
    if breed==6: brx*=.8
    if mode!=2:
        if breed in [0,3,4,5]:
            ell(cx+rx*.95,by+ry*.48,rx*.55,ry*.92,body,.09,angle=-.45,tex=.045)
        ell(cx,by,brx,bry,body,.065 if long else .006,tex=.045 if long else .02)
        if breed==2:
            ell(cx+brx*.48,by-.15*bry,brx*.45,bry*.65,black,.045,tex=.04)
        if breed==7:
            ell(cx,by,brx*.85,bry*.85,bluegray*.68,.065,tex=.05)
        for s in [-1,1]:
            legcolor=dark if breed==6 else body
            if breed==7: legcolor=tan
            ell(cx+s*rx*.48,by+bry*.55,rx*.28,bry*.65,legcolor,.04 if long else .003,tex=.03)
            paw=white if breed in [0,5] else legcolor
            ell(cx+s*rx*.48,by+bry*.95,rx*.38,ry*.22,paw,.04 if long else .002,tex=.025)
    # Neck/ruff.
    ell(cx,cy+ry*.7,rx*(1.1 if long else .7),ry*.85,body,.08 if long else .004,tex=.045 if long else .02)
    # Ears.
    for s in [-1,1]:
        if breed==2:
            ell(cx+s*rx*.88,cy+ry*.02,rx*.40,ry*.94,black,.075,angle=-s*.12,tex=.05)
        else:
            eh=1.05 if breed==1 else (.85 if breed==6 else (.55 if breed in [3,4] else .72))
            earcol=dark if breed in [0,5,6] else (head*.63 if breed==7 else head*.78)
            pts=[(cx+s*rx*.35,cy-ry*.52),(cx+s*rx*.91,cy-ry*(.8+eh)),(cx+s*rx*1.02,cy-ry*.18)]
            poly(pts,earcol)
            ip=[(cx+s*rx*.53,cy-ry*.57),(cx+s*rx*.87,cy-ry*(.68+eh)),(cx+s*rx*.86,cy-ry*.35)]
            inner=earcol*.6+np.array([.17,.10,.10])
            poly(ip,inner)
    # Coat field on face.
    u=(X-cx)/rx; v=(Y-cy)/ry
    hc=np.broadcast_to(head,(N,N,3)).copy()
    if breed in [0,5,6]:
        if breed==6:
            m=np.clip((1.14-np.sqrt((u/.96)**2+((v+.02)/1.05)**2))*4,0,1)
        else:
            m=np.clip((1.05-np.sqrt((u/.80)**2+((v+.02)/.87)**2))*8,0,1)
        hc=hc*(1-m[...,None])+dark*m[...,None]
        if breed==5 and k%4!=0:
            # Typical bicolor ragdoll inverted white V.
            blaze=np.clip((.13+.47*np.clip(v+.38,0,1.5)-abs(u))*28,0,1)
            hc=hc*(1-blaze[...,None])+white*blaze[...,None]
        if breed==0 and k%6==0:
            hc=hc*.8+cream*.2
    elif breed==2:
        blaze=np.clip((.13+.33*np.clip(v+.15,0,1.5)-abs(u))*30,0,1)
        hc=hc*(1-blaze[...,None])+white*blaze[...,None]
    elif breed==7:
        darktop=np.clip((-v-.35)*.55,0,.4)
        hc=hc*(1-darktop[...,None])+bluegray*.5*darktop[...,None]
        hc+=(.03*hair)[...,None]
    elif breed==1 and k%8 in [2,7]:
        patches=np.clip((1-np.minimum(((u-.45)/.4)**2+((v-.25)/.5)**2,((u+.45)/.4)**2+((v-.25)/.5)**2))*2,0,1)
        hc=hc*(1-patches[...,None])+tan*patches[...,None]
    ell(cx,cy,rx,ry,hc,.075 if long else .004,tex=.045 if long else .023)
    # Muzzle, with breed-dependent short/long face geometry.
    short=breed in [2,3]
    my=cy+ry*(.35 if short else .46)
    muzzle=head*.98+.015
    if breed in [0,6]: muzzle=dark*1.05
    if breed in [2,5]: muzzle=white
    if breed==4: muzzle=head*.75+np.array([.24,.25,.22])
    if breed==7: muzzle=tan*1.08
    for s in [-1,1]:
        ell(cx+s*rx*.20,my+ry*.09,rx*(.30 if cat else .36),ry*.25,muzzle,
            .035 if long else .003,tex=.02)
    # Eyes with sockets, colored irises, pupils and reflections.
    eyespace=.43 if breed not in [1,2] else .49
    ey=cy+ry*(.035 if short else -.04)
    eyeW=rx*(.20 if cat else .205); eyeH=ry*(.115 if cat else .16)
    if breed==3: eyeH=ry*.175; eyeW=rx*.20
    iris=np.array([.28,.56,.73]) if breed in [0,5,6] else (
        np.array([.66,.48,.17]) if breed==3 else np.array([.26,.16,.08]))
    for s in [-1,1]:
        ex=cx+s*rx*eyespace
        ell(ex,ey,eyeW*1.18,eyeH*1.23,head*.40,.005,tex=.005,shade=False)
        ell(ex,ey,eyeW,eyeH,[.035,.033,.031],tex=0,shade=False)
        ell(ex-s*eyeW*.05,ey,eyeH*.83,eyeH*.91,iris,tex=.012,shade=True)
        ell(ex-s*eyeW*.05,ey,eyeH*(.24 if cat and k%3 else .48),eyeH*.78,[.008,.01,.012],tex=0,shade=False)
        ell(ex-eyeH*.27,ey-eyeH*.30,eyeH*.21,eyeH*.19,[.92,.93,.91],tex=0,shade=False)
    # Nose and mouth.
    ny=my-ry*(.04 if cat else .02)
    nc=np.array([.16,.10,.10]) if breed==3 and np.mean(head)>.6 else np.array([.07,.055,.05])
    nw=rx*(.14 if cat else .22); nh=ry*(.09 if cat else .13)
    poly([(cx-nw,ny-nh*.5),(cx+nw,ny-nh*.5),(cx+nw*.5,ny+nh*.6),(cx,ny+nh),(cx-nw*.5,ny+nh*.6)],nc,soft=.003)
    ell(cx-nw*.25,ny-nh*.20,nw*.26,nh*.14,nc+.20,tex=0,shade=False,opacity=.6)
    line(cx,ny+nh*.8,cx,ny+ry*.20,[.16,.12,.11],width=.002)
    for s in [-1,1]:
        line(cx,ny+ry*.20,cx+s*rx*.18,ny+ry*.25,[.18,.14,.13],width=.002,opacity=.7)
    if cat and mode!=3:
        for s in [-1,1]:
            for t in [-1,0,1]:
                line(cx+s*rx*.28,my+ry*(.14+.06*t),cx+s*rx*(1.06+.12*(t==0)),my+ry*(.10+.20*t),
                     [.83,.81,.75],width=.001,opacity=.45)
    # Camera rotation, lighting, mild sensor noise and blur, all fixed in advance.
    angle=rg.uniform(-10,10)
    if abs(angle)>1:
        delta=img-bg
        delta=rotate(delta,angle,reshape=False,order=1,mode='constant',cval=0)
        img=bg+delta
    img=img*rg.uniform(.83,1.12)+rg.uniform(-.035,.035)
    img+=rr.normal(0,.008,(N,N,1))
    img=gaussian_filter(img,(rg.uniform(.15,.65),rg.uniform(.15,.65),0))
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return np.clip(img,0,1)

all_imgs=[]; meta=[]
for k in range(96):
    for b in range(8):
        all_imgs.append(render(b,k))
        meta.append((b,k,k//24))
rgb=np.asarray(all_imgs,dtype=np.float32)
inputs=((rgb-.5)/.25).transpose(0,3,1,2).reshape(len(rgb),-1)
# Fixed non-animal controls: colors/textures and point-coat patterns.
controls=[]
for k in range(32):
    rng=np.random.default_rng(99000+k)
    yy,xx=np.mgrid[:64,:64]/64
    cols=np.array([[.85,.80,.70],[.12,.11,.10],[.66,.42,.21],[.80,.80,.80],
                   [.33,.36,.40],[.45,.29,.20],[.3,.42,.2],[.65,.59,.50]])
    a=np.broadcast_to(cols[k%8],(64,64,3)).copy()
    t=gaussian_filter(rng.normal(size=(64,64)), .5 if k//8%2 else 2)
    t=t/t.std()
    a+=.07*t[...,None]
    if k>=16:
        mask=np.exp(-(((xx-.5)/.24)**2+((yy-.45)/.27)**2)*2)
        a=a*(1-mask[...,None])+cols[(k+3)%8]*mask[...,None]
    controls.append(np.clip(a,0,1))
controlrgb=np.array(controls,dtype=np.float32)
ctrl=((controlrgb-.5)/.25).transpose(0,3,1,2).reshape(32,-1)
np.save(P/'probe_inputs.npy',np.concatenate([inputs,ctrl]))
np.save(P/'probe_meta.npy',np.array(meta))
np.save(P/'probe_rgb.npy',rgb)
for t in range(50):
    np.save(P/f'probe_batch_{t:02d}.npy',np.concatenate([inputs,ctrl])[16*t:16*(t+1)])
print("Fixed bank:",inputs.shape,"plus",ctrl.shape,"controls")
print("Input range:",float(inputs.min()),float(inputs.max()))
# Print luminance thumbnails of a predetermined representative portrait.
chars=np.array(list(' .:-=+*#%@'))
for b in range(8):
    im=rgb[8*5+b].mean(2).reshape(32,2,32,2).mean((1,3))
    print(names[b])
    print('\n'.join(''.join(chars[np.minimum((im*10).astype(int),9)][r]) for r in range(32)))
