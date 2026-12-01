# WHY: Build a fixed, weight-independent probe bank from breed morphology and coat colours.
# This renders images only; it neither evaluates a network nor optimizes against its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
from pathlib import Path

root=Path("/work")
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
N=144
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N
Y=(Y+.5)/N

def render(breed, seed, style=0):
    r=np.random.default_rng(seed)
    # All appearance choices are independent of the network.
    noises=[gaussian_filter(r.normal(size=(N,N)),s) for s in [.45,1.1,2.4,5,12]]
    noises=[v/(v.std()+1e-9) for v in noises]
    indoor=r.random()<.55
    if indoor:
        bg=np.array(r.choice([[.48,.39,.31],[.68,.65,.61],[.29,.31,.34],
                              [.73,.62,.50],[.40,.31,.34],[.81,.80,.76]]))
    else:
        bg=np.array(r.choice([[.31,.40,.21],[.43,.48,.28],[.25,.34,.22],
                              [.56,.55,.46],[.37,.42,.44]]))
    im=np.clip(bg[None,None,:]+(.045*noises[4]+.025*noises[3])[...,None],0,1)
    if indoor:
        im*= (1+.09*(.5-Y))[...,None]
    else:
        im+=np.maximum(.42-Y,0)[...,None]*np.array([.11,.16,.20])

    cx=.5+r.uniform(-.055,.055)
    full=(style==1)
    cy=(.39 if full else .45)+r.uniform(-.025,.02)
    s=r.uniform(.90,1.08)*(0.73 if full else 1)
    light=r.uniform(-.65,-.15)
    warm=np.array([1.03,1,.95])
    coat=np.array([.80,.73,.63]); point=np.array([.24,.17,.13])
    if breed==0: # Birman: pointed, long cream coat, broad face and blue eyes
        coat=np.array([.88,.84,.74])+r.normal(0,.025,3)
        point=np.array(r.choice([[.27,.20,.16],[.36,.34,.34],[.39,.29,.22]]))
        rx,ry=.228*s,.235*s; fur=.010*s; ear=.15*s; eye=.039*s
    elif breed==5: # Ragdoll: cream/white long coat, usually bicolour/mitted
        coat=np.array([.91,.89,.83])+r.normal(0,.025,3)
        point=np.array(r.choice([[.34,.28,.25],[.43,.44,.45],[.26,.21,.19]]))
        rx,ry=.243*s,.24*s; fur=.012*s; ear=.14*s; eye=.038*s
    elif breed==6: # Siamese: short cream coat, narrow dark mask, large ears
        coat=np.array([.78,.72,.60])+r.normal(0,.03,3)
        point=np.array(r.choice([[.20,.14,.10],[.30,.25,.22],[.32,.33,.34]]))
        rx,ry=.192*s,.225*s; fur=.002*s; ear=.20*s; eye=.036*s
    elif breed==3: # Persian: round, flat-faced, long coat, multiple coat colours
        coat=np.array(r.choice([[.88,.87,.82],[.79,.75,.65],[.56,.57,.58],
                               [.80,.55,.32],[.30,.29,.28],[.69,.64,.56]]))
        point=coat*.83
        rx,ry=.253*s,.233*s; fur=.018*s; ear=.10*s; eye=.048*s
    elif breed==1: # Chihuahua: smooth coat, large erect ears and eyes
        coat=np.array(r.choice([[.72,.52,.32],[.81,.65,.43],[.88,.82,.68],
                               [.62,.40,.23],[.32,.23,.18],[.80,.68,.51]]))
        point=coat*.62
        rx,ry=.206*s,.214*s; fur=.002*s; ear=.25*s; eye=.047*s
    elif breed==2: # Japanese Chin: black/red and white, drop ears, flat muzzle
        coat=np.array([.91,.89,.83])
        point=np.array([.13,.12,.12] if r.random()<.8 else [.48,.25,.12])
        rx,ry=.241*s,.21*s; fur=.013*s; ear=.18*s; eye=.052*s
    elif breed==4: # Pomeranian: dense orange/cream ruff and small fox-like face
        coat=np.array(r.choice([[.80,.49,.22],[.86,.61,.32],[.75,.43,.18],
                               [.88,.79,.59],[.87,.66,.41],[.31,.27,.24]]))
        point=coat*.64
        rx,ry=.235*s,.225*s; fur=.024*s; ear=.12*s; eye=.031*s
    else: # Yorkshire Terrier: steel/dark body, tan face, long silky hair
        coat=np.array(r.choice([[.64,.43,.24],[.74,.55,.32],[.70,.51,.30],
                               [.56,.39,.24]]))
        point=np.array([.21,.22,.23])
        rx,ry=.213*s,.224*s; fur=.017*s; ear=.16*s; eye=.033*s
    coat=np.clip(coat,0,1)
    bicolor=(breed==5 and r.random()<.68)
    blacktan=(breed==1 and r.random()<.18)
    tabby=(breed==3 and r.random()<.24)
    eye_y=cy+(.005 if breed not in [3,2] else -.005)*s
    eye_dx=(.093 if breed not in [1,2,3] else .101)*s
    eye_colour=np.array([.29,.53,.68]) if breed in [0,5,6] else np.array([.39,.24,.10])
    if breed==3: eye_colour=np.array([.65,.43,.12])
    # Front-facing shaded ellipsoids with independent fine and coarse coat variation.
    def comp(col,alpha):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(col,im.shape)
        im=im*(1-alpha[...,None])+np.clip(col,0,1)*alpha[...,None]
    def blob(x,y,wx,wy,col,fluff=0,angle=0,texture=1,field=None):
        dx=X-x; dy=Y-y
        xx=np.cos(angle)*dx+np.sin(angle)*dy
        yy=-np.sin(angle)*dx+np.cos(angle)*dy
        u=xx/wx; v=yy/wy
        q=np.sqrt(u*u+v*v+1e-10)
        theta=np.arctan2(v,u)
        edge=(.30*noises[0]+.45*noises[1]+.4*np.sin(theta*39+noises[2]))*fluff/min(wx,wy)
        alpha=np.clip((1-q+edge)*N*min(wx,wy)*1.25+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(q,1)**2))
        sh=.69+.27*z+light*.14*u-.09*v
        tex=texture*(.025*noises[0]+.028*noises[1]+.018*noises[2])
        base=col if field is None else field
        if np.ndim(base)==1: base=np.broadcast_to(base,im.shape)
        comp(base*sh[...,None]+tex[...,None],alpha)
        return alpha
    def triangle(pts,col,soft=.005,field=None):
        a,b,c=np.asarray(pts)
        det=np.cross(b-a,c-a)
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/det
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/det
        m=np.minimum(np.minimum(u,v),1-u-v)
        alpha=np.clip(m/soft+.5,0,1)
        base=np.broadcast_to(col,im.shape).copy() if field is None else field
        base=base*(.93+.07*noises[2])[...,None]+.015*noises[0][...,None]
        comp(base,alpha)
    def line(x0,y0,x1,y1,col,width,opacity=1):
        dx=x1-x0; dy=y1-y0
        t=np.clip(((X-x0)*dx+(Y-y0)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x0-t*dx)**2+(Y-y0-t*dy)**2)
        comp(np.array(col),np.clip((width-d)*N+.5,0,1)*opacity)
    # A soft cast shadow anchors the animal in its surroundings.
    shadow=np.exp(-((X-cx)/(.30*s))**2-((Y-(.88 if full else .98))/.07)**2)*.20
    im*=1-shadow[...,None]
    body=coat.copy()
    if breed==7: body=point
    if breed==2:
        bodyfield=np.broadcast_to(coat,im.shape).copy()
        patches=(X<cx-.015*s)&(Y<.80)
        bodyfield[patches]=point
    else:
        bodyfield=np.broadcast_to(body,im.shape).copy()
    if full:
        # Seated animal: visible chest, paws and a curved flank/tail.
        if breed in [0,3,5,6]:
            blob(cx+.19*s,.77,.14*s,.18,coat*.83,fur,angle=-.4)
        else:
            blob(cx+.18*s,.71,.12*s,.18,body,fur,angle=-.4)
        blob(cx,.67,.23*s,.25,body,fur,field=bodyfield)
        for sign in [-1,1]:
            pawcol=np.array([.91,.89,.83]) if breed in [0,2,5] else coat
            blob(cx+sign*.11*s,.86,.072*s,.065,pawcol,fur*.4)
            if breed==6:
                blob(cx+sign*.11*s,.87,.06*s,.035,point,.001)
    else:
        blob(cx,.87,.31*s,.38*s,body,fur*1.2,field=bodyfield)
    # Chest bib/ruff.
    if breed in [0,5,2]:
        blob(cx,cy+.26*s,.22*s,.21*s,coat*1.025,fur*1.4)
    if breed==4:
        blob(cx,cy+.17*s,.31*s,.29*s,coat*1.08,fur*1.3)
    if breed==7:
        blob(cx,cy+.20*s,.22*s,.22*s,coat*.9,fur*1.3)
    # Ears.
    for sign in [-1,1]:
        if breed==2:
            blob(cx+sign*.23*s,cy+.005*s,.105*s,.235*s,point,fur*1.2,angle=sign*.17)
        else:
            outer=cx+sign*rx*.86
            topx=cx+sign*rx*(1.02 if breed in [1,6] else .74)
            topy=cy-ry*.70-ear
            pts=[(cx+sign*rx*.22,cy-ry*.65),(topx,topy),
                 (cx+sign*rx*1.03,cy-ry*.31)]
            ec=point if breed in [0,5,6] else coat*.85
            triangle(pts,ec,soft=.016)
            inn=np.array(pts)*.69+np.mean(pts,axis=0)*.31
            inner=ec*.65+np.array([.19,.11,.12])
            if breed in [0,5,6]: inner=ec*.7
            triangle(inn,inner,soft=.026)
    # Face coat markings.
    u=(X-cx)/rx; v=(Y-cy)/ry
    field=np.broadcast_to(coat,im.shape).copy()
    if breed in [0,5,6]:
        mask=np.exp(-((u/.92)**4+(v/.93)**4))
        mask=np.clip((mask-.12)/.73,0,1)
        if breed==6: mask=np.maximum(mask,.16*np.exp(-v*v))
        field=field*(1-mask[...,None])+point*mask[...,None]
        if bicolor:
            # Inverted white V, widening down the muzzle.
            half=.07+.52*np.clip((v+.64)/1.48,0,1)
            white=np.clip((half-np.abs(u))/.09+.5,0,1)
            white*=np.clip((v+.75)/.16,0,1)
            field=field*(1-white[...,None])+coat*white[...,None]
    elif breed==2:
        side=np.clip((np.abs(u)-(.18+.11*np.maximum(v,0)))/.10+.5,0,1)
        field=field*(1-side[...,None])+point*side[...,None]
    elif breed==7:
        dark=.19*np.exp(-((u/.50)**2+((v+.55)/.55)**2))
        field*=1-dark[...,None]
        # Long central-parted silky coat.
        hair=.045*np.sin(45*u+7*np.abs(v)+2*noises[2])
        field+=hair[...,None]
    elif blacktan:
        black=np.clip((-v+.35)/.25,0,1)
        field=field*(1-black[...,None])+np.array([.16,.13,.11])*black[...,None]
    elif tabby:
        stripes=np.maximum(0,np.cos(17*u+4*v+noises[2]))*.19
        field*=1-stripes[...,None]*np.clip(.7-v,0,1)[...,None]
    blob(cx,cy,rx,ry,coat,fur,field=field)
    # Modest lateral cheek volume.
    if breed in [0,3,4,5,7]:
        for sign in [-1,1]:
            cheek=coat if breed in [3,4,7] else (point*.55+coat*.45)
            if bicolor: cheek=coat*.96
            blob(cx+sign*.12*s,cy+.10*s,.12*s,.14*s,cheek,fur*.7)
    # Short mouth / muzzle lobes.
    nose_y=cy+(.076 if breed in [2,3] else .112)*s
    muzzle_y=nose_y+.025*s
    mc=coat*.88
    if breed in [0,6]: mc=point*1.3
    if breed==5: mc=coat if bicolor else point*1.25
    if breed==1: mc=coat*1.10
    if breed==2: mc=coat
    for sign in [-1,1]:
        blob(cx+sign*.038*s,muzzle_y,.068*s,.047*s,mc,fur*.15,texture=.5)
    # Eyes with lids, irises, pupils, and small specular highlights.
    for sign in [-1,1]:
        ex=cx+sign*eye_dx; ey=eye_y+r.uniform(-.003,.003)
        cat=breed in [0,3,5,6]
        eh=eye*(.67 if cat and breed!=3 else .90)
        blob(ex,ey,eye*1.16,eh*1.20,np.array([.10,.075,.06]),.0008,texture=.1)
        if breed==2:
            blob(ex,ey,eye,eh,np.array([.72,.69,.65]),0,texture=.1)
        else:
            blob(ex,ey,eye,eh,eye_colour*.55,0,texture=.1)
        blob(ex-sign*.002*s,ey,eye*.75,eh*.90,eye_colour,0,texture=.15)
        pupil_w=(.18 if cat and breed!=3 else .49)*eye
        blob(ex,ey,pupil_w,eh*.80,np.array([.018,.021,.023]),0,texture=0)
        blob(ex-eye*.23,ey-eh*.30,eye*.20,eye*.17,np.array([.91,.93,.94]),0,texture=0)
        line(ex-eye*.85,ey-eh*.62,ex+eye*.82,ey-eh*.66,[.12,.10,.09],.002*s,.8)
        if blacktan:
            blob(ex,ey-.055*s,.037*s,.016*s,coat,.001,texture=.3)
    # Nose, philtrum, lip line and whisker follicles.
    dog=breed not in [0,3,5,6]
    nw=(.040 if dog else .030)*s
    nh=(.024 if dog else .019)*s
    nc=np.array([.075,.064,.058]) if dog or breed in [0,5,6] else np.array([.43,.26,.25])
    if dog:
        blob(cx,nose_y,nw,nh,nc,0,texture=.1)
        for sign in [-1,1]:
            blob(cx+sign*nw*.55,nose_y+nh*.04,nw*.23,nh*.25,[.015,.014,.013],0,texture=0)
    else:
        triangle([(cx-nw,nose_y-nh*.40),(cx+nw,nose_y-nh*.40),
                  (cx,nose_y+nh)],nc,soft=.035)
    blob(cx-nw*.19,nose_y-nh*.30,nw*.33,nh*.14,nc+.19,0,texture=0)
    line(cx,nose_y+nh*.55,cx,nose_y+.041*s,[.13,.10,.09],.0015*s,.8)
    for sign in [-1,1]:
        line(cx,nose_y+.041*s,cx+sign*.043*s,nose_y+.034*s,[.17,.12,.10],.0012*s,.7)
        for k in range(3):
            px=cx+sign*(.039+.015*k)*s
            py=nose_y+(.018+.010*(k%2))*s
            blob(px,py,.002*s,.002*s,mc*.45,0,texture=0)
    # Whiskers are thin, low-contrast, and not identical across portraits.
    if breed in [0,3,5,6,7]:
        for sign in [-1,1]:
            for k in range(4):
                xx=cx+sign*.062*s; yy=nose_y+(.016+k*.011)*s
                ex=cx+sign*r.uniform(.23,.31)*s
                ey=yy+(k-1.5)*.026*s
                line(xx,yy,ex,ey,[.78,.77,.72],.00075*s,.55)
    # Sparse longer hairs provide coat flow rather than isotropic texture.
    if breed in [0,2,3,4,5,7]:
        for k in range(240):
            th=r.uniform(0,2*np.pi)
            rr=r.uniform(.58,1.05)
            xx=cx+rx*rr*np.cos(th); yy=cy+ry*rr*np.sin(th)
            length=r.uniform(.012,.043)*s*(1.5 if breed in [4,7] else 1)
            if breed==7: ang=1.57+np.sign(xx-cx)*r.uniform(-.38,.38)
            else: ang=th+r.normal(0,.2)
            # Fur ends avoid the middle of the eyes and muzzle.
            if abs(xx-cx)<.14*s and abs(yy-cy)<.15*s: continue
            hc=coat+r.uniform(-.11,.09)
            line(xx,yy,xx+length*np.cos(ang),yy+length*np.sin(ang),hc,.0008*s,.34)
    # Camera effects fixed by this renderer, not selected by model response.
    im=np.clip(im,0,1)
    im=rotate(im,r.uniform(-9,9),axes=(0,1),reshape=False,order=1,mode="nearest")
    im*=r.uniform(.88,1.08)*warm[None,None,:]
    im+=r.normal(0,.008,im.shape)
    im=gaussian_filter(im,sigma=(r.uniform(.25,.65),r.uniform(.25,.65),0))
    # Area-like resizing to 64x64.
    from scipy.ndimage import zoom
    im=zoom(im,(64/N,64/N,1),order=1)
    return np.clip(im,0,1)
'''
(root/"portrait_renderer.py").write_text(code)
ns={}
exec(code,ns)
render=ns["render"]
meta=[]
for batch in range(32):
    images=[]
    for j in range(8):
        for rep in range(2):
            k=2*batch+rep
            style=1 if k%4==3 else 0
            im=render(j,104729*j+7919*k+17041,style)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((batch,len(images)-1,j,k,style))
    np.save(root/f"portraits_{batch:02d}.npy",np.stack(images))
np.save(root/"portrait_metadata.npy",np.asarray(meta))
print("Created 32 fixed batches of 16 portraits (64 per breed).")
print("First batch range:",np.load(root/"portraits_00.npy").min(),np.load(root/"portraits_00.npy").max())
'''
# Rendering source was defined above; no network computation occurs.
