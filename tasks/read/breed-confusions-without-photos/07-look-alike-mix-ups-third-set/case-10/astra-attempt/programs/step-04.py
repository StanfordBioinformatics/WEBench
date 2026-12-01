# WHY: Construct fixed, knowledge-based synthetic probes without consulting network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
import itertools, json

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

N=192
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N
yy=(yy+.5)/N

def smooth(t):
    return np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))

def render(j, seed, family=0):
    rng=np.random.default_rng(120000+seed)
    def rand(a,b): return rng.uniform(a,b)
    bgtype=seed%5
    bgcols=np.array([[.39,.44,.28],[.61,.53,.43],[.73,.70,.65],[.29,.34,.39],[.48,.35,.27]])
    base=bgcols[bgtype]+rng.normal(0,.07,3)
    low=gaussian_filter(rng.normal(size=(N,N)),rng.uniform(7,18))
    low=low/max(low.std(),1e-8)
    im=np.clip(base[None,None,:]+.085*low[:,:,None]+rng.normal(0,.012,(N,N,3)),0,1)
    # Random blurred background objects, identical across breeds for a seed.
    for k in range(7):
        bx,by=rand(-.1,1.1),rand(-.1,1.1)
        rr=((xx-bx)/rand(.08,.35))**2+((yy-by)/rand(.08,.35))**2
        aa=np.exp(-rr*2)*rand(.05,.25)
        col=np.clip(base+rng.normal(0,.2,3),0,1)
        im=im*(1-aa[:,:,None])+col*aa[:,:,None]
    mode=seed%4
    cx=rand(.43,.57)
    cy=[.47,.39,.35,.44][mode]+rand(-.035,.035)
    scale=[1.16,.88,.73,1.02][mode]*rand(.92,1.08)
    angle=rand(-.14,.14)
    dx=(xx-cx)/scale
    dy=(yy-cy)/scale
    X=np.cos(angle)*dx+np.sin(angle)*dy
    Y=-np.sin(angle)*dx+np.cos(angle)*dy
    cat=j in [0,3,5,6]
    long=j in [0,2,3,4,5,7]
    hrx={0:.205,1:.171,2:.194,3:.225,4:.209,5:.214,6:.174,7:.187}[j]
    hry={0:.194,1:.172,2:.166,3:.192,4:.196,5:.193,6:.184,7:.181}[j]
    # Fixed distributions of commonly seen coats, independent of model outputs.
    point=np.array([[.19,.14,.12],[.34,.31,.30],[.43,.32,.25],[.28,.27,.29]])[seed%4]
    cream=np.array([[.81,.77,.66],[.83,.82,.78],[.87,.80,.68],[.76,.74,.70]])[seed%4]
    white=np.array([.91,.90,.86])
    if j in [0,5,6]:
        coat=cream
    elif j==3:
        coat=np.array([[.86,.85,.81],[.55,.55,.56],[.72,.46,.24],[.91,.88,.78],
                       [.29,.27,.26],[.78,.60,.40],[.88,.87,.85],[.48,.48,.49]])[seed%8]
    elif j==1:
        coat=np.array([[.70,.48,.27],[.79,.64,.44],[.40,.25,.15],[.83,.76,.63],
                       [.70,.40,.18],[.31,.24,.20],[.72,.59,.42],[.86,.84,.78]])[seed%8]
    elif j==2:
        coat=white
        point=np.array([.09,.08,.075]) if seed%5 else np.array([.42,.23,.12])
    elif j==4:
        coat=np.array([[.78,.46,.17],[.86,.64,.35],[.83,.71,.50],[.71,.39,.13],
                       [.89,.86,.77],[.28,.23,.20],[.84,.58,.26],[.87,.74,.51]])[seed%8]
    else:
        coat=np.array([[.64,.43,.24],[.76,.57,.35],[.70,.50,.28],[.80,.63,.39]])[seed%4]
    coat=np.clip(coat+rng.normal(0,.025,3),.04,.98)
    fnoise=gaussian_filter(rng.normal(size=(N,N)),.8)
    fnoise/=max(fnoise.std(),1e-8)
    coarse=gaussian_filter(rng.normal(size=(N,N)),4)
    coarse/=max(coarse.std(),1e-8)
    lightx=rand(-.5,.3)
    def paint(mask, colors, shade=None, texture=.03):
        nonlocal im
        col=np.broadcast_to(np.asarray(colors),(N,N,3)).copy()
        if shade is not None: col*=shade[:,:,None]
        col+=texture*fnoise[:,:,None]+.012*coarse[:,:,None]
        aa=np.clip(mask,0,1)[:,:,None]
        im=im*(1-aa)+np.clip(col,0,1)*aa
    def ellipse(ex,ey,rx,ry,col,fluff=0,texture=.025):
        qx=(X-ex)/rx; qy=(Y-ey)/ry
        rad=np.sqrt(qx*qx+qy*qy)
        ang=np.arctan2(qy,qx)
        edge=1+fluff*(.45*np.sin(ang*43)+.25*np.sin(ang*79+.7)+.3*coarse)
        aa=smooth((edge-rad)*N*min(rx,ry)*scale*.7+ .5)
        z=np.sqrt(np.maximum(0,1-np.minimum(rad,1)**2))
        shade=.65+.32*z-.14*qx+.05*(-qy)
        paint(aa,col,shade,texture)
        return aa,rad,ang
    def triangle(pts,col,soft=.008):
        a,b,c=[np.array(t) for t in pts]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
        v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den
        z=1-u-v
        aa=smooth(np.minimum(np.minimum(u,v),z)/soft+.5)
        paint(aa,col,texture=.025)
        return aa

    # Body and forelegs: crop varies from face close-up to a seated animal.
    bodycol=coat
    if j==7: bodycol=np.array([.25,.27,.29])
    if j==2: bodycol=white
    brx=.235 if long else .18
    bry=.37 if mode in [1,2] else .30
    bodymask,_,_=ellipse(0,.35,brx,bry,bodycol,.055 if long else .008,.035)
    if j==2:
        patch=np.exp(-((X+.15)/.14)**2-((Y-.32)/.27)**2)
        paint(bodymask*patch*.95,point,texture=.025)
    # Longitudinal/radiating fine fur modulation.
    if long:
        fur=(np.sin(170*np.arctan2(X,Y+.08)+8*coarse)+.5*np.sin(285*X+13*coarse))
        im=np.clip(im+bodymask[:,:,None]*fur[:,:,None]*.018,0,1)
    if mode in [1,2]:
        for s in [-1,1]:
            legcol=coat if j not in [0,5,6] else cream
            ellipse(s*.095,.53,.058,.19,legcol,.025 if long else .002)
            pawcol=white if j in [0,5,2] else (point if j==6 else legcol)
            ellipse(s*.098,.674,.073,.042,pawcol,.02 if long else .001)
    # Ears behind head.
    for s in [-1,1]:
        if j==2:
            ellipse(s*.195,-.035,.084,.188,point,.065,.045)
        else:
            eh={0:.17,1:.245,3:.125,4:.14,5:.15,6:.225,7:.18}[j]
            ew={0:.105,1:.13,3:.103,4:.094,5:.105,6:.125,7:.09}[j]
            earcol=point if j in [0,5,6] else coat*.78
            pts=[(s*(hrx-ew*.9),-.085),(s*(hrx+.015),-.10-eh),(s*(hrx+ew*.40),-.018)]
            triangle(pts,earcol,.028 if long else .014)
            ip=[(s*(hrx-ew*.45),-.10),(s*(hrx+.014),-.10-eh*.80),(s*(hrx+ew*.17),-.06)]
            inner=(earcol*.62+np.array([.46,.28,.25])*.38)
            triangle(ip,inner,.04)
    # Face surface. Breeds with points receive a dark central mask.
    facecol=np.broadcast_to(coat,(N,N,3)).copy()
    if j in [0,5,6]:
        rr=(X/(hrx*.94))**2+((Y+.005)/(hry*1.03))**2
        mask=np.exp(-rr*1.8)*1.7
        mask=np.clip(mask,0,1)
        if j==6: mask=np.clip(np.exp(-rr*1.35)*1.8,0,1)
        if j==5 and seed%4 in [0,1,2]:
            # Inverted white V, characteristic of bicolour ragdolls.
            halfwidth=.018+np.clip(Y+.07,0,.25)*.75
            blaze=smooth((halfwidth-np.abs(X))/.018+.5)
            mask*=1-blaze
        if j==0 and seed%8==7:
            mask*=.75
        facecol=cream[None,None,:]*(1-mask[:,:,None])+point[None,None,:]*mask[:,:,None]
    if j==2:
        dark=np.maximum(smooth((np.abs(X)-.062)/.025),smooth((-.085-Y)/.04))
        blaze=smooth((.033+np.maximum(Y+.1,0)*.13-np.abs(X))/.018)
        dark*=1-blaze
        facecol=white[None,None,:]*(1-dark[:,:,None])+point[None,None,:]*dark[:,:,None]
    if j==7:
        # Golden face, darker parted crown and silvery beard.
        crown=np.clip((-Y-.07)*4,0,.7)
        facecol=facecol*(1-crown[:,:,None])+np.array([.32,.28,.24])*crown[:,:,None]
    if j==1 and seed%4==2:
        blaze=smooth((.025+np.maximum(Y,0)*.2-np.abs(X))/.015)
        facecol=facecol*(1-blaze[:,:,None]*.7)+white*blaze[:,:,None]*.7
    fm,fr,fa=ellipse(0,0,hrx,hry,facecol,.048 if long else .004,.028 if long else .015)
    if long:
        if j==7:
            fur=np.sin(410*X+7*np.sin(18*Y)+5*coarse)+.5*np.sin(640*X+6*coarse)
        else:
            fur=np.sin(130*fa+18*fr+3*coarse)+.5*np.sin(233*fa+6*coarse)
        im=np.clip(im+fm[:,:,None]*fur[:,:,None]*.021,0,1)
    # Muzzle, cheeks and nose, with breed-dependent shortness.
    my={0:.078,1:.069,2:.045,3:.042,4:.075,5:.075,6:.09,7:.078}[j]
    muzzcol=(point*.9 if j in [0,6] else (white*.95 if j in [2,5] else coat*1.07))
    if j==3: muzzcol=coat*1.03
    for s in [-1,1]:
        ellipse(s*.035,my+.015,.055 if j!=6 else .047,.038,muzzcol,.015 if long else .001,.012)
    # Eyes: feline coloured irises versus larger dark dog eyes.
    ex={0:.080,1:.078,2:.083,3:.085,4:.075,5:.082,6:.072,7:.071}[j]
    ey={0:-.014,1:-.025,2:-.018,3:-.016,4:-.018,5:-.014,6:-.018,7:-.015}[j]
    erx=.037 if cat else (.038 if j in [1,2] else .028)
    ery=.024 if cat else (.034 if j in [1,2] else .025)
    if j==3: erx=.037; ery=.032
    for s in [-1,1]:
        ellipse(s*ex,ey,erx*1.2,ery*1.25,[.075,.064,.052],texture=0)
        iris=np.array([.31,.57,.70]) if j in [0,5,6] else (np.array([.68,.46,.13]) if cat else np.array([.14,.10,.068]))
        if j==3 and seed%8==0: iris=np.array([.37,.56,.63])
        ellipse(s*ex,ey,erx,ery,iris,texture=.005)
        ellipse(s*ex+.002,ey,.008 if cat else erx*.66,ery*.91,[.014,.017,.016],texture=0)
        ellipse(s*ex-.009,ey-.009,.0065,.0065,[.91,.93,.94],texture=0)
    # Nose.
    nc=np.array([.12,.085,.075]) if cat else np.array([.055,.050,.044])
    if j==3 or (j==5 and seed%4 in [0,1,2]): nc=np.array([.53,.30,.29])
    nw=.024 if cat else (.033 if j in [1,2] else .029)
    triangle([(-nw,my),(nw,my),(0,my+.026)],nc,.025)
    # Mouth/philtrum and whiskers, thin and low-contrast.
    mouth=np.exp(-((Y-(my+.031+.18*np.abs(X))) /.0035)**2)*np.exp(-(X/.048)**6)
    paint(mouth*.7,[.12,.105,.09],texture=0)
    if cat or j==7:
        for s in [-1,1]:
            for k in [-1,0,1]:
                x0=s*.045
                lin=my+.025+k*.012+(X-x0)*s*k*.19
                wh=np.exp(-((Y-lin)/.0015)**2)
                wh*=smooth((s*X-.045)/.02)*smooth((.22-s*X)/.035)
                paint(wh*.32,[.82,.81,.77],texture=0)
    # Exposure, colour temperature, depth blur and sensor noise.
    im=np.clip(im*rand(.84,1.14)+rand(-.025,.025),0,1)
    im=np.clip(im*np.array([rand(.96,1.05),1,rand(.95,1.05)]),0,1)
    if family==1:
        # A fixed alternative: off-centre framing and mild perspective-like resampling.
        shift=rand(-.07,.07)
        co_y=(yy+shift*xx)*N-.5
        co_x=(xx+rand(-.04,.04)*(yy-.5))*N-.5
        im=np.stack([map_coordinates(im[:,:,c],[co_y,co_x],order=1,mode="reflect") for c in range(3)],axis=-1)
    im=gaussian_filter(im,(rand(.35,.9),rand(.35,.9),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

def texture(seed):
    rng=np.random.default_rng(700000+seed)
    n=64
    Y,X=np.mgrid[0:n,0:n]
    colors=np.array([[.88,.86,.79],[.67,.62,.53],[.19,.15,.12],[.52,.50,.49],
                     [.78,.49,.22],[.57,.37,.19],[.12,.12,.13],[.91,.91,.89],
                     [.35,.49,.25],[.50,.35,.24],[.32,.48,.66],[.77,.68,.52],
                     [.27,.29,.33],[.77,.58,.36],[.63,.69,.73],[.34,.28,.24]])
    col=colors[seed%16]
    style=seed//16
    noise=rng.normal(size=(64,64))
    if style==0: pat=gaussian_filter(noise,3)
    elif style==1: pat=gaussian_filter(noise,(.6,3))
    elif style==2: pat=gaussian_filter(noise,(3,.6))
    elif style==3: pat=gaussian_filter(noise,1)
    elif style==4: pat=np.sin(X*.7+gaussian_filter(noise,2)*9)
    elif style==5: pat=np.sin(Y*.7+gaussian_filter(noise,2)*9)
    elif style==6: pat=np.cos(np.sqrt((X-32)**2+(Y-32)**2)*.6+gaussian_filter(noise,1)*3)
    else: pat=gaussian_filter(noise,5)
    pat=pat/max(pat.std(),1e-8)
    im=col[None,None,:]+.10*pat[:,:,None]
    if style in [6,7]:
        # Contrasting central coat patch.
        mask=np.exp(-((X-32)/16)**2-((Y-32)/20)**2)
        other=colors[(seed+5)%16]
        im=im*(1-mask[:,:,None])+other*mask[:,:,None]
    return ((np.clip(im,0,1).transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
meta=[]
for batch in range(40):
    ims=[]
    for seed in [2*batch,2*batch+1]:
        for j in range(8):
            ims.append(ns["render"](j,seed,0 if seed<64 else 1))
            meta.append(dict(batch=batch,j=j,seed=seed,kind="breed"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
for batch in range(40,48):
    ims=[]
    for seed in range((batch-40)*16,(batch-39)*16):
        ims.append(ns["texture"](seed))
        meta.append(dict(batch=batch,seed=seed,kind="texture"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
# Reserve two fixed batches for more framing variation, not adaptive probes.
for batch in range(48,50):
    ims=[]
    for seed in [80+2*(batch-48),81+2*(batch-48)]:
        for j in range(8):
            ims.append(ns["render"](j,seed,1))
            meta.append(dict(batch=batch,j=j,seed=seed,kind="breed"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
Path("/work/probe_meta.json").write_text(json.dumps(meta))

# Enumerate the interpretations permitted by the public planting law, before measurements.
def possibilities(quad):
    out=[]
    for perm in itertools.permutations(quad):
        p=dict(zip(quad,perm))
        seen=set(); lengths=[]
        for j in quad:
            if j not in seen:
                v=j; n=0
                while v not in seen:
                    seen.add(v); n+=1; v=p[v]
                lengths.append(n)
        if sorted(lengths) in ([1,1,1,1],[1,1,2],[2,2],[4]):
            out.append(perm)
    return out
cats=[0,3,5,6]; dogs=[1,2,4,7]
maps=[]
for a,b in itertools.product(possibilities(cats),possibilities(dogs)):
    p=np.arange(8)
    p[cats]=a; p[dogs]=b
    maps.append(p)
np.save("/work/prior_maps.npy",np.array(maps))
print("Saved 50 fixed batches, 800 probes,",len(maps),"candidate interpretations.")
# Text preview of one image from each breed.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    im=ns["render"](j,0)
    lum=(im*.25+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print("\nBREED",j)
    print("\n".join("".join(chars[np.clip((r*9).astype(int),0,9)]) for r in lum))
