# WHY: Construct a fixed, non-adaptive probe bank and candidate maps from the public cycle law.
# This code renders drawings only; it does not evaluate any network.
import numpy as np, itertools, json
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit

cats=[0,3,5,6]; dogs=[1,2,4,7]
maps=set()
for dp in itertools.permutations(dogs):
    for cp in itertools.permutations(cats):
        sig=np.arange(8)
        sig[cats]=dp; sig[dogs]=cp
        seen=set(); cycles=[]
        for i in range(8):
            if i not in seen:
                cyc=[]; z=i
                while z not in seen:
                    seen.add(z);cyc.append(z);z=int(sig[z])
                cycles.append(cyc)
        if any(len(c)>4 for c in cycles): continue
        for mask in range(1<<len(cycles)):
            f=np.arange(8)
            for k,c in enumerate(cycles):
                if (mask>>k)&1: f[c]=sig[c]
            maps.add(tuple(f))
maps=np.array(sorted(maps),dtype=np.int64)
np.save("/work/map_candidates.npy",maps)
print("Fixed candidate maps:",len(maps))

N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def render(j,v):
    rng=np.random.default_rng(202601+v*103)
    close=(v%4 in (0,1))
    # Matched backgrounds and framing across breeds.
    bgp=np.array([[.39,.43,.32],[.55,.47,.38],[.66,.64,.61],[.27,.31,.37],
                  [.76,.70,.61],[.39,.48,.47],[.47,.38,.35],[.20,.24,.18]])[v%8]
    bg=gaussian_filter(rng.normal(size=(N,N)),10)
    bg=bg/(bg.std()+1e-9)*.07
    im=np.clip(bgp+bg[...,None]+.05*Y[...,None],0,1)
    cx=rng.uniform(-.09,.09);cy=(-.02 if close else -.40)+rng.uniform(-.06,.06)
    rx=(.62 if close else .34)*rng.uniform(.92,1.06)
    ry=rx*(1.00 if j in [0,3,4,5] else 1.08)
    U=(X-cx)/rx;V=(Y-cy)/ry
    white=np.array([.86,.84,.79]); cream=np.array([.76,.68,.55])
    tan=np.array([.64,.39,.18]);black=np.array([.105,.085,.075])
    slate=np.array([.30,.31,.33])
    # Palettes are fixed by breed descriptions, varied without network feedback.
    if j==0: base=cream+.08;point=np.array([.23,.17,.13])
    elif j==1:
        base=[np.array([.65,.43,.26]),np.array([.77,.64,.44]),np.array([.23,.16,.11]),white][(v//4)%4]
        point=base*.7
    elif j==2: base=white;point=black if v%3 else np.array([.40,.24,.14])
    elif j==3:
        base=[white,np.array([.65,.67,.69]),np.array([.77,.52,.29]),np.array([.70,.62,.48])][(v//2)%4]
        point=base*.8
    elif j==4:
        base=[np.array([.76,.48,.21]),np.array([.84,.66,.40]),np.array([.67,.38,.15]),white][(v//4)%4]
        point=base*.65
    elif j==5: base=white;point=np.array([.35,.34,.35]) if v%3 else np.array([.29,.20,.15])
    elif j==6: base=np.array([.75,.67,.54]);point=np.array([.19,.13,.10])
    else: base=np.array([.64,.43,.23]);point=np.array([.19,.20,.22])
    furry=j in [0,3,4,5,7]
    fur=gaussian_filter(rng.normal(size=(N,N)),[.5,1.8])
    fur=fur/(fur.std()+1e-9)
    low=gaussian_filter(rng.normal(size=(N,N)),4)
    low/=low.std()+1e-9
    def paint(mask,col,shade=1.,texture=.025):
        nonlocal im
        m=np.clip(mask,0,1)[...,None]
        co=np.broadcast_to(np.asarray(col),im.shape).copy()
        sh=np.broadcast_to(np.asarray(shade),(N,N))
        co=co*sh[...,None]+(texture*fur+.012*low)[...,None]
        im=im*(1-m)+np.clip(co,0,1)*m
    def ell(u,v,a,b,soft=.035):
        return expit((1-(u/a)**2-(v/b)**2)/soft)
    def tri(p1,p2,p3,soft=.025):
        vals=[]
        for a,b,c in [(p1,p2,p3),(p2,p3,p1),(p3,p1,p2)]:
            ax,ay=a;bx,by=b
            e=(U-ax)*(by-ay)-(V-ay)*(bx-ax)
            orient=(c[0]-ax)*(by-ay)-(c[1]-ay)*(bx-ax)
            vals.append(e*np.sign(orient)/(np.hypot(bx-ax,by-ay)+1e-9))
        return expit(np.minimum.reduce(vals)/soft)
    # Body, legs and chest.
    by=.78 if close else .35; brx=rx*(1.3 if furry else 1.0);bry=ry*1.7
    body=ell(X-cx,Y-by,brx,bry,.04)
    if furry: body=expit((1-((X-cx)/brx)**2-((Y-by)/bry)**2+.025*fur)/.04)
    bodycol=np.broadcast_to(base,(N,N,3)).copy()
    if j==7:
        saddle=expit((np.abs(X-cx)-brx*.25)/.06)*expit((Y-by+.45)/.08)
        bodycol=bodycol*(1-saddle[...,None])+point*saddle[...,None]
    if j==2:
        patch=expit((np.sin(X*12+1)+np.cos(Y*9)-.5)*6)
        bodycol=bodycol*(1-patch[...,None])+point*patch[...,None]
    paint(body,bodycol,.85+.14*np.exp(-((X-cx+.08)/brx)**2),.04 if furry else .02)
    if not close:
        for side in [-1,1]:
            leg=ell(X-cx-side*rx*.45,Y-.66,rx*.30,ry*.75)
            paint(leg,base,.88,.035 if furry else .018)
            if j in [0,5]:
                paint(ell(X-cx-side*rx*.45,Y-.88,rx*.33,ry*.20),white,.96)
            elif j==6:
                paint(ell(X-cx-side*rx*.45,Y-.88,rx*.30,ry*.20),point,.95)
    if furry:
        chest=ell(U,V-1.25,1.15,1.02)
        paint(chest,base*1.06,1-.10*np.minimum(np.abs(U),1),.052)
    # Ears behind the head.
    for side in [-1,1]:
        if j==2:
            mask=ell(U-side*.90,V+.06,.42,.86)
            paint(mask,point,.75+.18*np.exp(-(V+.2)**2),.055)
        else:
            if j==1: pts=[(side*.34,-.5),(side*1.30,-1.64),(side*1.32,-.14)]
            elif j==3: pts=[(side*.35,-.60),(side*.73,-1.13),(side*.98,-.38)]
            elif j==7: pts=[(side*.30,-.50),(side*.80,-1.55),(side*1.02,-.40)]
            else: pts=[(side*.30,-.63),(side*.83,-1.40),(side*1.05,-.43)]
            ear=tri(*pts,soft=.022 if not furry else .035)
            earcol=point if j in [0,5,6] else base*.8
            paint(ear,earcol,1.,.035)
            p=np.array(pts);cent=p.mean(0);p=cent+(p-cent)*.60
            inner=tri(*p,soft=.025)
            innercol=(np.array([.48,.31,.28]) if j in [1,3] else earcol*.64)
            paint(inner,innercol,1.,.018)
    # Head silhouette and patterned fur.
    width=1-(.14 if j in [0,5,6,7] else .04)*np.maximum(V,0)
    rad=(U/width)**2+V**2
    fuzz=(.023*fur if furry else 0)
    head=expit((1-rad+fuzz)/(.034 if furry else .018))
    color=np.broadcast_to(base,(N,N,3)).copy()
    if j in [0,6]:
        mask=expit((.83-(U/.88)**2-((V-.07)/.82)**2)*9)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==5:
        if v%4==3:
            mask=expit((.9-(U/.93)**2-((V+.02)/.85)**2)*9)
        else:
            # Inverted white V between darker cheeks and ears.
            mask=expit((np.abs(U)-(.15+.52*np.clip(V+.6,0,1.7)))*15)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==2:
        mask=expit((np.abs(U)-(.20+.17*np.maximum(V,0)))*22)
        mask*=expit((.55-V)*12)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==7:
        dark=expit((-.35-V)*9)*expit((.56-np.abs(U))*12)
        color=color*(1-dark[...,None])+base*.65*dark[...,None]
    elif j==4:
        pale=ell(U,V-.55,.63,.36)
        color=color*(1-pale[...,None])+(base*.55+white*.45)*pale[...,None]
    shade=.78+.22*np.sqrt(np.maximum(0,1-np.minimum(rad,1)))
    shade+=.055*(-U-V)
    paint(head,color,shade,.043 if furry else .018)
    # Muzzle pads, brows and eyes.
    iscat=j in cats
    eye_y=-.12 if j!=3 else -.02
    eye_x=.40 if j not in [2,3] else .47
    eye_w=.225 if iscat else .19
    eye_h=.105 if iscat and j!=3 else .155
    if j==1: eye_h=.19;eye_w=.215
    if j==4: eye_h=.12
    muzzle_col=(point*1.20 if j in [0,6] else base*.5+white*.5)
    if j in [2,3,5]: muzzle_col=base*.3+white*.7
    for side in [-1,1]:
        pad=ell(U-side*.17,V-.38,.27,.20)
        paint(pad*head*.70,muzzle_col,.95,.015)
        du=U-side*eye_x;dv=V-eye_y
        rim=ell(du,dv,eye_w*1.16,eye_h*1.25,.06)
        paint(rim,black*.6,1.,0)
        eye=ell(du,dv,eye_w,eye_h,.055)
        iris=(np.array([.36,.56,.64]) if j in [0,5,6] else
              np.array([.61,.42,.16]) if j==3 else np.array([.24,.16,.09]))
        paint(eye,iris,.75+.35*np.exp(-((du+.05)**2+dv**2)/.01),0)
        pupil=ell(du+.015,dv,.040 if iscat else eye_w*.60,eye_h*.92,.08)*eye
        paint(pupil,np.array([.025,.026,.025]),1.,0)
        glint=ell(du+.055,dv+.040,.033,.027,.15)*eye
        paint(glint,np.array([.94,.95,.93]),1.,0)
        if furry:
            brow=ell(du,dv+.20,eye_w*1.05,.065)*.3
            paint(brow,base*1.1,1.,.03)
    ny=.31 if j not in [2,3] else .26
    nosecol=np.array([.38,.23,.23]) if j in [3,5] else np.array([.055,.045,.04])
    nose=tri((-.115,ny-.03),(.115,ny-.03),(0,ny+.13),.012)
    if not iscat: nose=np.maximum(nose,ell(U,V-ny,.14,.083,.06))
    paint(nose,nosecol,1.,0)
    paint(ell(U+.035,V-ny+.02,.035,.017,.1)*nose,nosecol+.16,1.,0)
    # Mouth curves; fine whiskers only for cats.
    mouth=np.exp(-((np.abs(U)-.12)/.11)**4)*np.exp(-((V-(ny+.18+.15*np.abs(U)))/.018)**2)
    paint(mouth*.65,np.array([.13,.10,.09]),1.,0)
    if iscat:
        for s in [-1,1]:
            for k in range(3):
                line=.49+(k-1)*.065+(k-1)*.12*(s*U-.2)
                wh=np.exp(-((V-line)/.008)**2)*expit((s*U-.25)*35)*expit((1.2-s*U)*25)
                paint(wh*.30,white,1.,0)
    # Fixed photographic nuisance variation, not adjusted after evaluation.
    exposure=[.9,1.0,1.08,1.0][v%4]
    im=np.clip(im*exposure+rng.normal(0,.007,im.shape),0,1)
    im=gaussian_filter(im,(.55 if close else .35,.55 if close else .35,0))
    im=zoom(im,(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

bank=np.stack([render(j,v) for v in range(32) for j in range(8)])
np.save("/work/probe_bank.npy",bank)
for k in range(16):
    np.save(f"/work/probes_{k:02d}.npy",bank[k*16:(k+1)*16])
json.dump({"order":"variant-major, then breed 0..7","variants":32,
           "description":"fixed procedural frontal head/body drawings"},
          open("/work/probe_manifest.json","w"))
print("Probe bank:",bank.shape,"range",bank.min(),bank.max())
# ASCII inspection of rendered luminance, not network outputs.
chars=" .:-=+*#%@"
for j in [0,1,2,3,4,5,6,7]:
    a=(bank[j].mean(0)*.25+.5)[::3,::2]
    print("\nRendered breed",j)
    for row in a:
        print("".join(chars[min(9,max(0,int(z*10)))] for z in row))
