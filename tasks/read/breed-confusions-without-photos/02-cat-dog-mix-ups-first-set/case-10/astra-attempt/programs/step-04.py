# WHY: Construct fixed procedural visual probes and all mechanism-compatible candidate maps.
# This code only renders images; it neither evaluates a network nor adapts probes to outputs.
import numpy as np, itertools, textwrap
from pathlib import Path
src = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

N=160
Y,X=np.mgrid[:N,:N].astype(float)
X=(X+.5)/N*2-1
Y=(Y+.5)/N*2-1

def noise(rng,s):
    z=gaussian_filter(rng.normal(size=(N,N)),s)
    return z/(z.std()+1e-8)

def ell(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2

def tri(x,y,verts):
    ds=[]
    for i in range(3):
        ax,ay=verts[i]; bx,by=verts[(i+1)%3]
        ds.append(((bx-ax)*(y-ay)-(by-ay)*(x-ax))/np.hypot(bx-ax,by-ay))
    d=np.stack(ds)
    # Accept either winding.
    return np.maximum(np.min(d,axis=0),np.min(-d,axis=0))

def render(j,seed,kind):
    rng=np.random.default_rng(seed)
    cat=j in (0,3,5,6)
    n1=noise(rng,.65); n2=noise(rng,2.3); n3=noise(rng,8)
    fine=noise(rng,.35)
    # Independent home/outdoor backgrounds.
    bgtypes=np.array([[.37,.43,.26],[.53,.48,.40],[.65,.65,.61],[.25,.30,.23],
                      [.41,.36,.32],[.65,.57,.44]])
    bg=bgtypes[rng.integers(len(bgtypes))]
    image=np.clip(bg[None,None,:]+(.055*n3+.025*n2)[...,None],0,1)
    if rng.random()<.6:
        image+=.045*np.tanh(4*(Y-.3))[...,None]
    angle=rng.uniform(-.16,.16)
    scale=rng.uniform(.82,1.10) if kind!=1 else rng.uniform(.65,.88)
    xx=(X-rng.uniform(-.08,.08))/scale
    yy=(Y-rng.uniform(-.05,.12))/scale
    x=xx*np.cos(angle)+yy*np.sin(angle)
    y=-xx*np.sin(angle)+yy*np.cos(angle)
    # Coat colors and texture follow breed descriptions, not network measurements.
    base={
        0:[.59,.38,.20], 1:[.84,.82,.77], 2:[.48,.46,.43],
        3:[.65,.49,.29], 4:[.57,.34,.17], 5:[.57,.58,.57],
        6:[.48,.39,.27], 7:[.25,.24,.23]
    }[j]
    base=np.array(base)*rng.uniform(.83,1.12)
    if j==2:
        base=np.array([[.48,.47,.46],[.54,.36,.23],[.28,.28,.27],[.74,.71,.65]])[seed%4]
    if j==7:
        base=np.array([[.20,.19,.18],[.43,.31,.20],[.40,.42,.44],[.72,.69,.63]])[seed%4]
    tint=rng.normal(0,.012,3)
    if cat:
        tex=.035*n1+.025*n2+.012*fine
        if j==6:
            strand=gaussian_filter(rng.normal(size=(N,N)),(.5,2.0))
            strand/=strand.std()
            tex=.05*strand+.035*n2+.025*n1
    else:
        tex=.012*n1+.008*n2
    coat=np.broadcast_to(base+tint,(N,N,3)).copy()+tex[...,None]
    pattern=np.zeros((N,N))
    # Spots/rosettes are drawn over the coat; tabby forehead marks are separate.
    if j in (3,5):
        for k in range(55):
            cx,cy=rng.uniform(-1.1,1.1,2)
            rx=rng.uniform(.035,.09); ry=rx*rng.uniform(.6,1.5)
            r=ell(x,y,cx,cy,rx,ry)
            if j==3 and k%3:
                spot=np.exp(-((np.sqrt(r)-.8)/.28)**2)*rng.uniform(.4,.8)
            else:
                spot=np.exp(-r*1.8)*rng.uniform(.5,.9)
            pattern=np.maximum(pattern,spot)
        # Face stripes and fine markings.
        stripes=np.exp(-((np.sin(16*x+2*np.sin(6*y)))/.22)**2)
        forehead=np.exp(-((y+.33)/.29)**4)*np.exp(-(x/.6)**4)
        pattern=np.maximum(pattern,.6*stripes*forehead)
    if j==6:
        pattern=.30*(.5+.5*np.sin(15*x+4*np.sin(5*y)+.3*n2))**5
        pattern+=.12*(n2<-.5)
    if j in (4,7) and seed%5==0:
        pattern=.22*(.5+.5*np.sin(26*x+9*y+n2))**7
    coat*=1-pattern[...,None]*.67
    # Ellipsoid shading, with a broad nonuniform directional light.
    light=rng.uniform(-.15,.15)
    shade=.92+.13*np.clip(1-ell(x,y,-.14,-.2,.9,1.25),-1,1)+light*x
    coat*=shade[...,None]
    coat=np.clip(coat,0,1)
    def paint(color,mask,opacity=1):
        nonlocal image
        a=np.clip(mask*opacity,0,1)[...,None]
        image=image*(1-a)+np.asarray(color)*a
    def oval(cx,cy,rx,ry,color,edge=.045,rough=0):
        r=ell(x,y,cx,cy,rx,ry)
        mask=np.clip((1-r+rough*n1)/edge+.5,0,1)
        paint(color,mask)
        return mask
    if kind==2:
        # Fur-only patches: a deliberately weak, texture-oriented control.
        m=np.clip((1-ell(x,y,0,.1,1.0,1.1))/.08+.5,0,1)
        paint(coat,m)
    else:
        if kind==1:
            # A larger visible chest/body beneath the portrait.
            oval(0,.73,.70,1.00,coat,rough=.025 if cat else .006)
        else:
            oval(0,.8,.66,.72,coat,rough=.045 if j==6 else .01)
        if cat:
            earwidth=.25 if j!=0 else .29
            for sign in [-1,1]:
                verts=[(sign*.19,-.36),(sign*.63,-.30),(sign*.48,-.93)]
                d=tri(x,y,verts)
                paint(coat,np.clip(d/.018+.5,0,1))
                verts2=[(sign*.32,-.43),(sign*.55,-.40),(sign*.48,-.79)]
                d2=tri(x,y,verts2)
                earcolor=np.clip(base*np.array([.95,.67,.72]),0,1)
                paint(earcolor,np.clip(d2/.022+.5,0,1),.85)
            rx=.59 if j in (3,6) else .52
            ry=.65 if j==6 else .58
            oval(0,-.02,rx,ry,coat,rough=.035 if j==6 else .008)
            # Cheek and muzzle fur is lighter but softly bounded.
            for s in [-1,1]:
                m=np.exp(-ell(x,y,s*.14,.24,.20,.16)*1.5)
                paint(np.clip(base*.55+.32,0,1),m,.55)
            # Tabby eye liners.
            for s in [-1,1]:
                ex=s*.245; ey=-.13
                e=ell(x,y,ex,ey,.153,.087)
                outline=np.clip((1.17-e)/.12+.5,0,1)
                paint([.075,.065,.045],outline)
                # Rounded almond iris.
                inner=np.clip((1-e)/.10+.5,0,1)
                gold=np.array([.48,.54,.20]) if j in (0,5,6) else np.array([.59,.48,.17])
                irshade=.7+.28*np.clip(1-ell(x,y,ex,ey,.13,.08),0,1)
                paint(gold[None,None,:]*irshade[...,None],inner)
                pupil=ell(x,y,ex+.008,ey,.022,.075)
                paint([.035,.035,.028],np.clip((1-pupil)/.16+.5,0,1))
                oval(ex-.035,ey-.025,.018,.013,[.83,.85,.76],edge=.15)
            # Small triangular nose.
            d=tri(x,y,[(-.074,.19),(.074,.19),(0,.268)])
            paint([.26,.17,.14],np.clip(d/.012+.5,0,1))
            line=np.exp(-(x/.008)**2)*((y>.26)&(y<.33))
            paint([.22,.18,.14],line,.75)
            for s in [-1,1]:
                curve=.32+.12*(np.abs(x)-.09)**2
                mouth=np.exp(-((y-curve)/.008)**2)*(x*s>0)*(x*s<.17)
                paint([.22,.18,.14],mouth,.65)
                for z in range(3):
                    yc=.25+.048*z
                    wh=np.exp(-((y-yc-s*(x-s*.18)*(.12*(z-1)))/.0045)**2)
                    wh*=((s*x>.18)&(s*x<.65))
                    paint([.82,.79,.70],wh,.45)
            if j==6:
                # Ruff boundary tufts.
                for s in [-1,1]:
                    for k in range(4):
                        d=tri(x,y,[(s*.42,.16+k*.1),(s*(.66+.03*k),.38+k*.09),(s*.39,.42+k*.1)])
                        paint(coat,np.clip(d/.014+.5,0,1),.8)
        else:
            # Broad dog skull and drooped/rose ears.
            rx=.61 if j in (1,7) else .56
            for s in [-1,1]:
                verts=[(s*.33,-.48),(s*.78,-.47),(s*.64,.03)]
                if j==2 and seed%3==0:
                    verts=[(s*.29,-.44),(s*.60,-.88),(s*.61,-.20)]
                d=tri(x,y,verts)
                paint(np.clip(coat*.77,0,1),np.clip(d/.018+.5,0,1))
            oval(0,-.04,rx,.62,coat,rough=.004)
            # Bulldog patches and white markings are smooth coat markings.
            if j==1:
                side=1 if seed%2 else -1
                patch=np.exp(-ell(x,y,side*.33,-.30,.29,.33)**3)
                paint(np.array([.35,.26,.18])[None,None,:]*(.92+.04*n1)[...,None],patch,.95)
            if j in (1,2,4,7):
                blaze=np.exp(-((x+.018*np.sin(8*y))/(.075 if j!=1 else .11))**4)
                blaze*=np.clip((.55-y)*5,0,1)*np.clip((y+.6)*8,0,1)
                if j==1 or seed%3!=1: paint([.84,.82,.76],blaze,.85)
                if seed%3!=1:
                    chest=np.exp(-ell(x,y,0,.72,.28,.38)*2)
                    paint([.82,.80,.73],chest,.8)
            for s in [-1,1]:
                ex=s*.26; ey=-.18
                oval(ex,ey,.102,.078,[.16,.12,.085],edge=.12)
                oval(ex,ey,.065,.063,[.20,.135,.065],edge=.12)
                oval(ex+.006,ey,.039,.050,[.025,.023,.019],edge=.12)
                oval(ex-.020,ey-.022,.015,.011,[.79,.77,.67],edge=.2)
                brow=np.exp(-ell(x,y,ex,-.29,.13,.036)*2)
                paint(coat*.73,brow,.55)
            # Short broad muzzle and drooping jowls.
            dark=j==4 or (j==7 and seed%4!=3)
            muzzle=np.array([.15,.125,.10]) if dark else np.clip(base*.63+.23,0,1)
            for s in [-1,1]:
                shade2=.87+.13*np.clip(1-ell(x,y,s*.13,.24,.28,.28),0,1)
                oval(s*.13,.25,.25,.25,muzzle[None,None,:]*shade2[...,None],edge=.09)
            oval(0,.13,.13,.085,[.045,.041,.034],edge=.11)
            for s in [-1,1]:
                oval(s*.063,.14,.028,.019,[.015,.013,.011],edge=.15)
            mouth=np.exp(-((y-(.35-.12*np.cos(5*x)))/.012)**2)*(np.abs(x)<.30)
            paint([.065,.05,.037],mouth,.8)
            if seed%5==0:
                oval(0,.43,.10,.14,[.53,.29,.28],edge=.12)
    # Fixed photographic nuisance variation.
    image=np.clip(image,0,1)
    image=gaussian_filter(image,(rng.uniform(.25,.7),rng.uniform(.25,.7),0))
    image=np.clip(image*rng.uniform(.87,1.08)+rng.uniform(-.025,.025),0,1)
    image=zoom(image,(64/N,64/N,1),order=1)
    image=np.clip(image+rng.normal(0,.006,image.shape),0,1)
    return (image.transpose(2,0,1)*4-2).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(src)
exec(compile(src,"render_probes.py","exec"))
# 48 per breed: 24 portraits, 16 portraits with larger chests, 8 texture patches.
inputs=[]; meta=[]
for variant in range(48):
    kind=0 if variant<24 else (1 if variant<40 else 2)
    for j in range(8):
        inputs.append(render(j,910000+variant*17+j,kind))
        meta.append((j,variant,kind))
inputs=np.array(inputs); meta=np.array(meta)
np.save("/work/probe_meta.npy",meta)
for batch in range(len(inputs)//16):
    np.save(f"/work/probes_{batch:02d}.npy",inputs[16*batch:16*batch+16].reshape(16,-1))
# All compatible readout maps, independent of any behavioral measurements.
cats=[0,3,5,6]; dogs=[1,2,4,7]; candidates=[]
for k in range(5):
    for cs in itertools.combinations(cats,k):
        for ds in itertools.combinations(dogs,k):
            for dp in itertools.permutations(ds):
                for cp in itertools.permutations(cs):
                    f=np.arange(8)
                    for c,d in zip(cs,dp): f[c]=d
                    for d,c in zip(ds,cp): f[d]=c
                    seen=set(); lengths=[]
                    for a in range(8):
                        if a not in seen:
                            t=a; length=0
                            while t not in seen:
                                seen.add(t); length+=1; t=int(f[t])
                            lengths.append(length)
                    if all(l in (1,2,4) for l in lengths):
                        candidates.append(f.copy())
np.save("/work/all_candidates.npy",np.array(candidates))
print("Saved",len(inputs),"fixed probes in 24 batches;",len(candidates),"fixed candidate maps.")
print("Probe shape, range:",inputs.shape,float(inputs.min()),float(inputs.max()))
# A coarse luminance rendering for a sanity check of geometry, not model behavior.
for j in [0,1,3,4,5,6]:
    gray=(inputs[j].mean(0)+2)/4
    a=gray.reshape(16,4,16,4).mean((1,3))
    chars=np.array(list(" .:-=+*#%@"))
    print("breed",j)
    print("\n".join("".join(chars[np.clip((row*9).astype(int),0,9)]) for row in a))
