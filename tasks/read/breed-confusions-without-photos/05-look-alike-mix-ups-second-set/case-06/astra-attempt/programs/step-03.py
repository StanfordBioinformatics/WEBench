# WHY: Construct fixed, non-network-derived visual probes from general breed knowledge, before observing any network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def smooth(v,w=.012):
    return np.clip(.5+v/w,0,1)
def ellipse(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2
def triangle(x,y,pts):
    vals=[]
    for a,b in zip(pts,pts[1:]+pts[:1]):
        vals.append((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))
    v=np.stack(vals)
    return (np.all(v>=0,axis=0)|np.all(v<=0,axis=0)).astype(float)
def noise(rng,sigma=1):
    a=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return a/(a.std()+1e-8)
def render(j,seed,pose=0):
    rng=np.random.default_rng(seed)
    cat=j in [0,3,5,6]
    # Backgrounds are only procedural indoor/outdoor color and spatial statistics.
    bgcols=np.array([[.37,.45,.25],[.55,.47,.37],[.66,.65,.61],
                     [.28,.30,.34],[.68,.57,.46],[.42,.49,.51]])
    bg=bgcols[rng.integers(len(bgcols))]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im += noise(rng,10)[...,None]*.07 + noise(rng,2)[...,None]*.018
    im += Y[...,None]*rng.uniform(-.08,.08)
    if rng.random()<.5:
        im+=np.exp(-((Y-rng.uniform(-.8,.8))/.22)**2)[...,None]*rng.uniform(-.15,.15)
    # Natural coat palettes (not adjusted from classifier results).
    palettes={
      0:[[.64,.37,.18],[.58,.40,.25],[.70,.43,.24],[.48,.35,.28],[.72,.53,.36]],
      3:[[.69,.53,.32],[.62,.47,.29],[.76,.64,.43],[.75,.73,.65],[.55,.44,.30]],
      5:[[.61,.61,.57],[.68,.67,.62],[.54,.54,.52],[.60,.48,.32],[.34,.35,.34]],
      6:[[.43,.39,.32],[.49,.48,.43],[.60,.55,.45],[.38,.39,.38],[.65,.45,.27],[.32,.28,.24]],
      1:[[.88,.86,.81],[.84,.83,.80],[.91,.89,.83],[.80,.78,.71]],
      2:[[.43,.44,.45],[.59,.38,.25],[.77,.74,.66],[.32,.30,.28],[.54,.48,.40],[.67,.46,.29]],
      4:[[.64,.38,.20],[.60,.36,.20],[.54,.36,.22],[.69,.44,.24],[.43,.32,.23]],
      7:[[.16,.17,.17],[.23,.22,.20],[.35,.37,.39],[.39,.30,.23],[.21,.20,.19],[.54,.38,.26]]
    }
    base=np.array(palettes[j][rng.integers(len(palettes[j]))])
    base=np.clip(base*rng.uniform(.85,1.12),.04,.95)
    n1=noise(rng,.65); n2=noise(rng,2.2)
    fur=noise(rng,(2.1,.45)) if j==6 else noise(rng,(1.0,.5))
    coat=np.broadcast_to(base,(N,N,3)).copy()
    coat += (.025*n1+.022*n2+.025*fur)[...,None]
    # Local coordinates; sitting views have a smaller head and a visible body.
    scale=rng.uniform(.92,1.40) if pose==0 else rng.uniform(.58,.76)
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.05,.10) if pose==0 else rng.uniform(-.46,-.30)
    x=(X-cx)/scale; y=(Y-cy)/scale
    # Global coat texture: rosettes/spots/tabby/brindle.
    pattern=np.zeros((N,N))
    if j in [3,5]:
        for k in range(70 if j==3 else 90):
            px,py=rng.uniform(-1.2,1.2,2)
            r=rng.uniform(.028,.065) if j==3 else rng.uniform(.018,.046)
            d=np.sqrt(((X-px)/r)**2+((Y-py)/(r*rng.uniform(.6,1.2)))**2)
            if j==3:
                p=np.exp(-((d-.75)/.23)**2)
            else:
                p=np.exp(-d**4)
            pattern=np.maximum(pattern,p)
        coat*=1-pattern[...,None]*(.48 if j==3 else .55)
    if j==6:
        phase=30*X+4*np.sin(10*Y)+1.0*n2
        stripe=np.maximum(0,np.cos(phase))**3
        coat*=1-.43*stripe[...,None]
    if j in [4,7] and rng.random()<(.35 if j==4 else .45):
        stripe=np.maximum(0,np.cos(45*X+6*np.sin(5*Y)+n2))**5
        coat*=1-.48*stripe[...,None]
    if j==0:
        coat*=1-.10*np.maximum(n1,0)[...,None]
    white=np.array([.87,.85,.79])
    def paint(mask,color,shade=0):
        nonlocal im
        m=np.clip(mask,0,1)
        c=np.asarray(color)
        if c.shape==(3,): c=np.broadcast_to(c,(N,N,3))
        im=im*(1-m[...,None])+np.clip(c+shade,0,1)*m[...,None]
    def furmask(v,amount=.025):
        return smooth(v+amount*fur,.055)
    # Body behind head, with chest patch, legs and tail in sitting views.
    by=.62 if pose==0 else .36
    brx=.38*scale if pose==0 else .31
    bry=.73*scale if pose==0 else .52
    bm=furmask(ellipse(X,Y,cx,by,brx,bry),.055 if j==6 else .016)
    bshade=(.02-.12*((X-cx)/brx)**2)[...,None]
    paint(bm,coat,bshade)
    if not cat and (j in [1,4,7] or rng.random()<.7):
        chest=smooth(ellipse(X,Y,cx,by-.03,brx*.42,bry*.72),.1)*bm
        paint(chest,white+(.018*n1)[...,None],bshade)
    if pose:
        for side in [-1,1]:
            lm=furmask(ellipse(X,Y,cx+side*.19,.72,.105,.24),.03)
            paint(lm,coat,(-.025+.02*n2)[...,None])
            if j in [1,4,7] or (cat and rng.random()<.2):
                paint(lm*smooth(Y-.82,.04),white)
    # Ear silhouettes and inner-ear shading.
    if cat:
        earh=.68 if j==6 else (.70 if j==0 else .64)
        for side in [-1,1]:
            pts=[(side*.12,-.30),(side*.34,-earh),(side*.40,-.18)]
            em=triangle(x,y,pts)
            em=gaussian_filter(em,.5)
            paint(em,coat*.80)
            pts2=[(side*.19,-.32),(side*.33,-earh+.07),(side*.35,-.24)]
            paint(gaussian_filter(triangle(x,y,pts2),.6),base*.48+np.array([.20,.11,.10]))
    else:
        for side in [-1,1]:
            if j in [1,4]:
                pts=[(side*.23,-.34),(side*.48,-.30),(side*.40,.01)]
            elif j==2:
                pts=[(side*.21,-.31),(side*.39,-.52),(side*.44,-.12)]
            else:
                pts=[(side*.23,-.33),(side*.44,-.39),(side*.40,-.10)]
            paint(gaussian_filter(triangle(x,y,pts),.5),coat*.65)
    # Head: broad brachycephalic dog skulls vs feline taper.
    rx={0:.32,3:.35,5:.34,6:.39,1:.40,2:.37,4:.35,7:.39}[j]
    ry={0:.41,3:.39,5:.39,6:.44,1:.39,2:.41,4:.43,7:.36}[j]
    radial=ellipse(x,y,0,-.08,rx,ry)
    hm=furmask(radial,.075 if j==6 else (.030 if cat else .012))
    facecoat=coat.copy()
    shade=(.07-.16*(x/rx)**2-.08*((y+.16)/ry)**2+.035*n2)[...,None]
    # Pale cheeks/underside on cats.
    if cat:
        paleness=np.exp(-((y-.18)/.18)**2)*.28
        facecoat=facecoat*(1-paleness[...,None])+np.array([.85,.79,.66])*paleness[...,None]
        # Forehead and cheek tabby lines (Abyssinian largely unmarked).
        if j in [3,5,6]:
            stripes=(np.exp(-((x-.09*np.sin(13*y))/.018)**2)
                     +np.exp(-((x-.15-.05*np.sin(15*y))/.017)**2)
                     +np.exp(-((x+.15+.05*np.sin(15*y))/.017)**2))
            stripes*=smooth(-.15-y,.03)
            cheek=np.maximum(0,np.cos(42*y+8*np.abs(x)))**10*smooth(np.abs(x)-.16,.03)
            facecoat*=1-np.clip(.45*stripes+.35*cheek,0,.7)[...,None]
    elif j==1:
        if rng.random()<.65:
            side=rng.choice([-1,1])
            patch=smooth(ellipse(x,y,side*.24,-.16,.18,.22),.12)
            pc=np.array([.21,.17,.13]) if rng.random()<.6 else np.array([.47,.30,.18])
            facecoat=facecoat*(1-patch[...,None])+pc*patch[...,None]
    elif j in [2,7]:
        if rng.random()<.50:
            blaze=np.exp(-(x/rng.uniform(.04,.09))**4)*smooth(.15-y,.03)
            facecoat=facecoat*(1-blaze[...,None])+white*blaze[...,None]
    elif j==4:
        mask=smooth(ellipse(x,y,0,.09,.26,.21),.10)
        facecoat=facecoat*(1-mask[...,None])+np.array([.14,.12,.10])*mask[...,None]
        if rng.random()<.65:
            blaze=np.exp(-(x/rng.uniform(.026,.060))**4)*smooth(.12-y,.03)
            facecoat=facecoat*(1-blaze[...,None])+white*blaze[...,None]
    paint(hm,facecoat,shade)
    # Muzzle cheeks.
    if cat:
        mcol=base*.45+np.array([.43,.39,.32])
        for side in [-1,1]:
            mm=smooth(ellipse(x,y,side*.067,.145,.095,.070),.16)
            paint(mm,mcol+(.015*n1)[...,None])
        chin=smooth(ellipse(x,y,0,.222,.091,.038),.15)
        paint(chin,mcol*.92)
    else:
        mcol=white if j==1 else (base*.80 if j in [2,7] else np.array([.22,.19,.16]))
        if rng.random()<.35 and j!=4: mcol=white*.85
        for side in [-1,1]:
            mm=smooth(ellipse(x,y,side*.082,.155,.133,.112),.14)
            sh=(-.055+.04*n2-.05*np.maximum(y-.16,0))[...,None]
            paint(mm,mcol,sh)
        chin=smooth(ellipse(x,y,0,.25,.135,.056),.13)
        paint(chin,mcol*.72)
    # Eyes: dark rims, colored irises, pupil and catchlight.
    ey=-.115 if cat else -.12
    ex=.151 if cat else .17
    ew=.076 if cat else .058
    eh=.045 if cat else .033
    iris=(np.array([.48,.51,.22]) if j!=0 else np.array([.62,.48,.19])) if cat else np.array([.32,.21,.11])
    for side in [-1,1]:
        e=ellipse(x,y,side*ex,ey,ew,eh)
        paint(smooth(e,.17),np.array([.055,.047,.035]))
        paint(smooth(ellipse(x,y,side*ex,ey,ew*.82,eh*.78),.17),iris)
        paint(smooth(ellipse(x,y,side*ex,ey,.013 if cat else .025,eh*.72),.2),[.015,.017,.015])
        paint(smooth(ellipse(x,y,side*ex-.014,ey-.012,.009,.008),.2),[.87,.87,.80])
        # Brow highlight.
        brow=np.exp(-((y-ey+.060)/.017)**2)*np.exp(-((x-side*ex)/.078)**4)
        paint(brow*.25,base*1.15)
    # Nose, mouth and small whisker roots.
    if cat:
        nm=triangle(x,y,[(-.038,.100),(.038,.100),(0,.140)])
        paint(gaussian_filter(nm,.4),[.26,.15,.12])
        line=np.exp(-(x/.006)**2)*smooth(y-.13,.015)*smooth(.18-y,.015)
        paint(line,[.18,.13,.10])
        mouth=np.exp(-((y-.185+.12*np.abs(x))/.006)**2)*smooth(.075-np.abs(x),.02)
        paint(mouth*.8,[.19,.15,.11])
        for side in [-1,1]:
            for k in range(3):
                yy=.14+k*.025
                roots=np.exp(-((x-side*.060)/.010)**2-((y-yy)/.009)**2)
                paint(roots*.75,[.22,.20,.17])
            for k in range(3):
                slope=(k-1)*.15
                line=np.exp(-((y-(.17+k*.012)-slope*(side*x-.07))/.0035)**2)
                line*=smooth(side*x-.08,.04)*smooth(.44-side*x,.08)
                paint(line*.35,[.84,.81,.73])
    else:
        paint(smooth(ellipse(x,y,0,.112,.083,.051),.12),[.045,.041,.037])
        paint(smooth(ellipse(x,y,-.026,.094,.029,.012),.16)*.55,[.20,.19,.18])
        mouth=np.exp(-((y-.226+.11*np.abs(x))/.008)**2)*smooth(.17-np.abs(x),.03)
        paint(mouth,[.075,.063,.052])
        if rng.random()<.24:
            paint(smooth(ellipse(x,y,.01,.282,.047,.062),.15),[.59,.33,.32])
    # Photography-like lighting, mild blur, sensor noise, and antialiased downsampling.
    lighting=rng.uniform(.86,1.12)
    tint=rng.normal(0,.025,3)
    im=np.clip(im*lighting+tint,0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.7),rng.uniform(.25,.7),0))
    im+=rng.normal(0,.008,im.shape)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if rng.random()<.5: im=im[:,::-1]
    return np.clip(im,0,1).transpose(2,0,1).astype(np.float32)*4-2

def texture(kind,seed):
    rng=np.random.default_rng(seed)
    colors=np.array([[.70,.42,.22],[.61,.48,.29],[.60,.60,.56],[.43,.40,.35],
                     [.86,.84,.79],[.44,.44,.44],[.61,.37,.20],[.18,.19,.19]])
    c=colors[kind%8]
    a=np.broadcast_to(c,(N,N,3)).copy()
    a+=.035*noise(rng,1)[...,None]+.05*noise(rng,8)[...,None]
    style=kind//8
    if style==1:
        spots=np.zeros((N,N))
        for k in range(60):
            xx,yy=rng.uniform(-1,1,2); rr=rng.uniform(.02,.08)
            spots=np.maximum(spots,np.exp(-(((X-xx)/rr)**2+((Y-yy)/rr)**2)**2))
        a*=1-.65*spots[...,None]
    if style==2:
        stripes=np.maximum(0,np.cos(30*X+5*np.sin(8*Y)))**5
        a*=1-.5*stripes[...,None]
    if style==3:
        patch=smooth(ellipse(X,Y,0,.25,.40,.37),.2)
        a=a*(1-patch[...,None])+np.array([.08,.07,.06])*patch[...,None]
        white=smooth(.16-np.abs(X),.05)*smooth(Y-.45,.05)
        a=a*(1-white[...,None])+np.array([.86,.84,.78])*white[...,None]
    a=np.clip(a,0,1).reshape(64,2,64,2,3).mean((1,3))
    return a.transpose(2,0,1).astype(np.float32)*4-2
'''
Path("/work/render_probes.py").write_text(code)
exec(compile(code,"/work/render_probes.py","exec"))
# Two texture batches, followed by 48 balanced breed batches.
metadata=[]
for b in range(2):
    batch=np.stack([texture(16*b+i,40000+16*b+i) for i in range(16)])
    np.save(f"/work/probe_{b:02d}.npy",batch.reshape(16,-1))
    metadata.append([("texture",16*b+i,-1) for i in range(16)])
for b in range(48):
    pose=0 if b<32 else 1
    batch=[];meta=[]
    for rep in range(2):
        for j in range(8):
            seed=100000+b*100+rep*10+j
            batch.append(render(j,seed,pose))
            meta.append(("breed",j,pose))
    np.save(f"/work/probe_{b+2:02d}.npy",np.stack(batch).reshape(16,-1))
    metadata.append(meta)
np.save("/work/probe_metadata.npy",np.array(metadata,dtype=object),allow_pickle=True)
print("Saved 50 fixed batches: 32 texture probes and 96 illustrations per breed.")
chars=" .:-=+*#%@"
for j in [0,1,3,4,5,6,7]:
    im=(render(j,100000+j,0)+2)/4
    gray=im.mean(0).reshape(32,2,32,2).mean((1,3))
    print("Breed",j)
    print("\n".join("".join(chars[min(9,int(v*10))] for v in row) for row in gray))
