# WHY: Construct fixed, non-optimized procedural inputs from general breed descriptions.
# No network is evaluated. The output-analysis rule is fixed before EXECUTE.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua",
       "Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian","Ragdoll",
       "Russian Blue","Samoyed","Shiba Inu"]
# Traits: head width, head height, ear style, ear length, fur length, muzzle width.
traits=[
(.49,.48,"drop",.83,.02,.40),(.44,.48,"drop",.57,.02,.36),
(.43,.46,"up",.38,.025,.29),(.46,.46,"up",.34,.065,.29),
(.50,.46,"up",.29,.035,.31),(.39,.43,"up",.58,.025,.26),
(.42,.47,"up",.40,.025,.28),(.51,.51,"drop",.43,.085,.43),
(.37,.48,"up",.49,.015,.28),(.49,.45,"up",.33,.12,.28),
(.47,.47,"up",.35,.09,.30),(.42,.49,"up",.43,.025,.27),
(.50,.46,"up",.36,.12,.38),(.46,.48,"up",.39,.035,.36)]
basecols=np.array([
[172,113,64],[177,119,66],[171,125,72],[214,204,181],[112,119,128],
[193,159,112],[153,151,140],[224,220,207],[39,33,29],[197,142,76],
[219,209,189],[112,122,132],[234,232,222],[192,126,62]],float)/255
cats={2,3,4,6,10,11}
nside=128
gy,gx=np.mgrid[:nside,:nside]
gx=(gx+.5)/nside*2-1
gy=(gy+.5)/nside*2-1
def smoothstep(v,width=.025):
    return np.clip(.5+v/width,0,1)
def render(j,v):
    rng=np.random.default_rng(48017+v)
    angle=rng.uniform(-.10,.10)
    zoom=[.87,.94,1.03,.90,1.00,.91,1.04,.96][v]
    x=(np.cos(angle)*gx+np.sin(angle)*gy-rng.uniform(-.055,.055))/zoom
    y=(-np.sin(angle)*gx+np.cos(angle)*gy-rng.uniform(-.035,.035))/zoom
    bgcols=np.array([[.49,.52,.36],[.65,.59,.49],[.43,.49,.36],[.60,.58,.54],
                     [.58,.57,.47],[.37,.45,.36],[.65,.59,.52],[.52,.55,.49]])
    bg=bgcols[v]
    bnoise=gaussian_filter(rng.normal(size=(nside,nside)),5)
    bnoise/=bnoise.std()
    image=np.clip(bg[None,None,:]+.045*bnoise[...,None]+.04*y[...,None],0,1)
    fur=gaussian_filter(rng.normal(size=(nside,nside)),.5)
    fur/=fur.std()
    coarse=gaussian_filter(rng.normal(size=(nside,nside)),2.0)
    coarse/=coarse.std()
    hw,hh,ear,elen,fluff,mw=traits[j]
    headcy=-.20
    X=x/hw
    Y=(y-headcy)/hh
    theta=np.arctan2(Y,X)
    fringe=fluff*(.35*np.sin(33*theta+.3*v)+.28*np.sin(57*theta+v)
                  +.2*np.sin(19*theta+.7*v))
    base=basecols[j].copy()
    if j==5:
        base=[np.array([.77,.65,.46]),np.array([.88,.84,.71]),np.array([.27,.20,.14]),
              np.array([.65,.43,.23])][v%4]
    if j==9:
        base=[np.array([.80,.59,.32]),np.array([.88,.81,.63]),
              np.array([.65,.44,.23]),np.array([.78,.52,.25])][v%4]
    def paint(mask,col,texture=True,shade=None):
        nonlocal image
        col=np.broadcast_to(np.asarray(col,float),image.shape).copy()
        if texture:
            col += ((.018+.14*fluff)*fur+.017*coarse)[...,None]
        if shade is not None: col*=shade[...,None]
        mask=np.clip(mask,0,1)
        image=image*(1-mask[...,None])+np.clip(col,0,1)*mask[...,None]
    body_r=(x/(hw*1.34))**2+((y-.70)/.86)**2
    body=smoothstep(1-body_r+.7*fringe,.055)
    bcol=base.copy()
    if j in {0,1}: bcol=np.array([.20,.16,.12])
    paint(body,bcol,shade=.83+.12*np.clip(-x,-1,1))
    chest=body*smoothstep(1-(x/(hw*.72))**2-((y-.75)/.72)**2,.09)
    if j in {0,1,3,5,7,9,10,12,13}: paint(chest,np.array([.88,.85,.76]))
    if j==8:
        paint(chest,np.array([.46,.28,.13]))
    # Ears, behind the face.
    for side in [-1,1]:
        if ear=="up":
            ex=side*.72
            ey=-.81
            eh=elen/hh
            eycoord=(Y-ey)/eh
            halfwidth=.40*np.clip(eycoord+1,0,1.2)
            em=smoothstep(halfwidth-np.abs(X-ex),.045)*smoothstep(-eycoord,.06)*smoothstep(eycoord+1,.06)
            ec=base*.89
            if j in {3,10}: ec=np.array([.30,.24,.20])
            paint(em,ec)
            im=smoothstep(halfwidth*.60-np.abs(X-ex),.04)*smoothstep(-eycoord-.12,.06)*smoothstep(eycoord+.80,.06)
            inner=np.array([.52,.39,.35]) if j in cats else base*.62
            paint(im,inner)
        else:
            ex=side*.88
            ey=-.20+elen/(hh*3.0)
            rr=((X-ex)/.36)**2+((Y-ey)/(elen/hh))**2
            em=smoothstep(1-rr+.7*fringe,.07)
            ec=base*.77
            if j==7: ec=np.array([.77,.75,.67])
            paint(em,ec,shade=.86+.10*np.clip(-side*X,-1,1))
    # Head and coat markings.
    hr=X*X+Y*Y
    hm=smoothstep(1-hr+fringe,.045)
    shade=.79+.19*np.sqrt(np.clip(1-hr,0,1))-.065*X-.045*Y
    coat=np.broadcast_to(base,image.shape).copy()
    if j in {2,6}:
        points=np.array([[-.70,-.45],[-.40,-.75],[.08,-.83],[.43,-.67],[.73,-.33],
                         [-.77,.00],[.74,.17],[-.66,.43],[.55,.55],[-.25,-.35],[.27,-.37]])
        marks=np.zeros_like(X)
        for k,(px,py) in enumerate(points):
            r=((X-px)/(.07+.025*(k%3)))**2+((Y-py)/(.10+.02*(k%2)))**2
            if j==2: m=np.exp(-((r-.7)/.6)**2)
            else: m=np.exp(-r*1.6)
            marks=np.maximum(marks,m)
        coat*=1-.58*marks[...,None]
        stripes=np.exp(-((X*3.3-np.round(X*3.3))/.13)**2)*np.clip((-Y-.4)*1.8,0,1)
        coat*=1-.37*stripes[...,None]
    if j in {3,10}:
        point=smoothstep(.93-(X/.91)**2-((Y+.02)/1.02)**2,.5)
        dark=np.array([.32,.26,.22]) if v%3 else np.array([.43,.43,.44])
        coat=coat*(1-point[...,None])+dark*point[...,None]
        if j==10 and v%4!=0:
            white=smoothstep(Y+.52-1.40*np.abs(X),.08)
            coat=coat*(1-white[...,None])+np.array([.89,.87,.81])*white[...,None]
    if j in {0,1}:
        flame=smoothstep(.13+.12*np.clip(Y,0,1)-np.abs(X),.045)
        coat=coat*(1-flame[...,None])+np.array([.90,.87,.79])*flame[...,None]
    if j==8 or (j==5 and v%4==2):
        tan=(np.exp(-((np.abs(X)-.36)/.15)**2-((Y+.24)/.12)**2)+
             np.exp(-((np.abs(X)-.42)/.23)**2-((Y-.42)/.25)**2))
        tan=np.clip(tan,0,1)
        coat=coat*(1-tan[...,None])+np.array([.61,.38,.18])*tan[...,None]
    if j==7 and v%3==0:
        mask=np.exp(-((np.abs(X)-.55)/.37)**2-((Y+.20)/.43)**2)
        coat=coat*(1-.4*mask[...,None])
    if j==13:
        white=smoothstep(Y-.04+.48*np.abs(X),.13)
        coat=coat*(1-white[...,None])+np.array([.88,.85,.75])*white[...,None]
    paint(hm,coat,shade=shade)
    # Muzzle, nose, eyes and mouth.
    muzzle=smoothstep(1-(X/mw)**2-((Y-.41)/.25)**2,.09)*hm
    mc=base*.98+.02
    if j in {0,1,2,6,7,9,12,13}: mc=np.array([.86,.83,.73])
    if j in {3,10}: mc=np.array([.55,.48,.42]) if j==3 else np.array([.89,.86,.79])
    if j==8: mc=np.array([.45,.28,.15])
    paint(muzzle,mc,shade=.88-.08*X)
    iris=np.array([.30,.22,.10])
    if j in {3,10}: iris=np.array([.30,.49,.67])
    if j in {2,4}: iris=np.array([.59,.46,.16])
    if j in {6,11}: iris=np.array([.40,.53,.31])
    ew=.123 if j in cats else .095
    if j==5: ew=.153
    if j==8: ew=.085
    for side in [-1,1]:
        ex=side*(.37 if j in cats else .39)
        ey=-.09
        eh=ew*(.80 if j==11 else .91)
        er=((X-ex)/ew)**2+((Y-ey)/eh)**2
        paint(smoothstep(1.25-er,.13)*hm,[.12,.10,.08],False)
        paint(smoothstep(.90-er,.13)*hm,iris,False)
        pr=((X-ex)/(ew*(.27 if j in cats else .68)))**2+((Y-ey)/(eh*.84))**2
        paint(smoothstep(1-pr,.14)*hm,[.025,.025,.023],False)
        highlight=np.exp(-((X-ex+.024)/.022)**2-((Y-ey+.027)/.022)**2)
        paint(highlight*.85*hm,[.96,.96,.94],False)
        if j==0:
            lid=np.exp(-((X-ex)/.15)**4-((Y-ey-.12)/.025)**2)
            paint(lid*.40*hm,[.48,.31,.27],False)
    nw=.079 if j in cats else (.14 if j in {0,1,7,12,13} else .11)
    nose=smoothstep(nw*(1-.65*np.clip((Y-.32)/.12,0,1))-np.abs(X),.02)
    nose*=smoothstep(Y-.29,.025)*smoothstep(.43-Y,.025)*hm
    nosecol=[.28,.20,.19] if j in {2,6} else [.075,.065,.060]
    paint(nose,nosecol,False)
    line=np.exp(-(X/.012)**2)*smoothstep(Y-.41,.025)*smoothstep(.56-Y,.025)
    mouth=np.exp(-((Y-(.55-.18*np.abs(X)))/.014)**2)*smoothstep(.25-np.abs(X),.025)
    paint(np.clip(line+mouth*.65,0,1)*hm,[.19,.15,.13],False)
    if j in cats:
        for side in [-1,1]:
            for slope in [-.25,.05,.30]:
                whisk=np.exp(-((Y-(.42+slope*(side*X-.24)))/.009)**2)
                whisk*=smoothstep(side*X-.24,.05)*smoothstep(.93-side*X,.05)*hm
                paint(whisk*.27,[.79,.77,.70],False)
    # Downsample analytically rendered pixels; add fixed, mild sensor-like noise.
    small=image.reshape(64,2,64,2,3).mean(axis=(1,3))
    small=np.clip(small+rng.normal(0,.004,small.shape),0,1)
    return ((small.transpose(2,0,1)-.5)/.25).astype(np.float64)

images=np.stack([render(j,v) for j in range(14) for v in range(8)])
assert images.shape==(112,3,64,64) and np.isfinite(images).all()
pairs=[np.flatnonzero(row).tolist() for row in np.asarray(W["pairs_onehot"])]
manifest=[]
for k,pair in enumerate(pairs):
    indices=[j*8+v for j in pair for v in range(8)]
    fn=f"/work/fixed_portraits_pair{k}.npy"
    np.save(fn,images[indices].reshape(16,-1))
    digest=hashlib.sha256(open(fn,"rb").read()).hexdigest()
    manifest.append({"file":fn,"breeds":pair,"sha256":digest})
np.save("/work/all_fixed_portraits.npy",images)
design={"names":names,"pairs":pairs,"variants_per_breed":8,"manifest":manifest,
        "fixed_statistic":"P[j] = mean_v(log1p(l2_norm(g[j,v])))",
        "fixed_absence_score":"s[j] = P[partner(j)] - P[j]",
        "uncertainty":"Procedural portraits are not natural photographs; feature norm is not calibrated absence evidence."}
with open("/work/probe_design.json","w") as f: json.dump(design,f,indent=2)
print(json.dumps(design,indent=2))
