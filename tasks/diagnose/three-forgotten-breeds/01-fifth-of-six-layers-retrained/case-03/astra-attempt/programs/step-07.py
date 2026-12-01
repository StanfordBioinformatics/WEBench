# WHY: Construct a fixed, non-adaptive suite of synthetic animal portraits using geometric shapes and textures, not network computation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(42173)
H=128
yy,xx=np.mgrid[:H,:H]/(H-1)*2-1
# kind, coat, ear-style, head-width, head-height, muzzle-width, muzzle-length, fluff, mask
spec=[
('dog','white','drop',.48,.53,.30,.21,.03,.0),
('dog','brown','rose',.44,.53,.26,.22,.03,.1),
('cat','point','point',.40,.47,.21,.13,.20,.85),
('dog','fawn','drop',.44,.56,.27,.23,.03,.90),
('cat','gray','point',.45,.46,.24,.13,.13,.0),
('dog','fawn','point',.33,.43,.18,.17,.04,.1),
('cat','tabby','point',.38,.48,.19,.15,.06,.0),
('dog','brown','long',.35,.59,.23,.30,.03,.0),
('dog','cream','long',.39,.45,.21,.17,.30,.0),
('dog','silver','point',.42,.48,.22,.22,.30,.35),
('dog','gold','drop',.46,.57,.28,.27,.25,.85),
('cat','tabby','point',.40,.56,.22,.20,.30,.0),
('dog','blacktan','point',.30,.48,.17,.25,.03,.0),
('cat','cream','small',.43,.44,.25,.10,.33,.0),
('dog','orange','point',.38,.42,.20,.16,.38,.0),
('dog','fawn','drop',.45,.44,.30,.18,.04,.98)]
colors={'white':[.86,.84,.79], 'brown':[.35,.20,.12], 'point':[.80,.75,.64],
        'fawn':[.65,.45,.27], 'gray':[.44,.46,.49], 'tabby':[.53,.50,.42],
        'cream':[.83,.78,.66], 'silver':[.57,.56,.53], 'gold':[.57,.36,.15],
        'blacktan':[.12,.10,.085], 'orange':[.77,.44,.15]}
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
def make(j,v):
    kind,coat,ear,hw,hh,mw,ml,fluff,mask=spec[j]
    x=xx-rng.uniform(-.10,.10); y=yy-rng.uniform(-.06,.06)
    scale=rng.uniform(.88,1.14)
    x=x/scale; y=y/scale
    # Multi-scale texture and nonuniform background.
    noise=rng.normal(size=(H,H))
    tex=.040*gaussian_filter(noise,.5)+.055*gaussian_filter(noise,2)
    coarse=gaussian_filter(rng.normal(size=(H,H)),12)
    coarse=coarse/(coarse.std()+1e-8)
    bg=np.array([.30,.36,.25]) if v%3==0 else np.array([.48,.43,.36]) if v%3==1 else np.array([.65,.63,.58])
    bg=np.clip(bg+rng.normal(0,.09,3),.1,.9)
    im=bg[:,None,None]+.07*coarse[None,:,:]
    base=np.array(colors[coat])*rng.uniform(.83,1.15)
    def paint(a,c,t=1):
        nonlocal im
        cc=np.asarray(c)
        if cc.ndim==1: cc=cc[:,None,None]+t*tex[None,:,:]
        im=im*(1-a[None,:,:])+cc*a[None,:,:]
    def ell(cx,cy,rx,ry,sharp=80):
        return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)*sharp)
    # Body and neck.
    paint(ell(0,.92,.63+fluff,.74,25),base*.90)
    if j in [0,1,3,7,8]:
        paint(ell(0,1.0,.29,.53,25),np.array([.83,.81,.75]))
    # Ears behind head.
    for side in [-1,1]:
        ex=side*hw*.83
        if ear in ['point','small']:
            eh=.33 if ear=='point' else .23
            ew=.19 if kind=='dog' else .17
            if j==5: eh=.40; ew=.25
            if j==11: eh=.40
            ey=-hh*.73
            width=ew*np.clip((y-(ey-eh))/eh,0,1)
            a=sigmoid((width-np.abs(x-ex))*90)*sigmoid((y-(ey-eh))*90)*sigmoid((ey+.12-y)*80)
            ec=base*.65 if coat!='point' else np.array([.24,.18,.14])
            paint(a,ec)
            inner=a*ell(ex,ey-.06,ew*.45,eh*.56,40)
            paint(inner,base*.48+np.array([.08,.025,.025]))
        else:
            length=.40 if ear=='long' else .29
            ec=base*.60
            if j in [3,15]: ec=np.array([.15,.11,.09])
            paint(ell(side*hw*.99,-.13,.17,length,25),ec)
    # Furred head outline.
    radial=np.sqrt((x/hw)**2+((y+.07)/hh)**2)
    angle=np.arctan2((y+.07)/hh,x/hw)
    edge=1+fluff*.20*np.sin(27*angle)+fluff*.11*np.sin(51*angle)
    face=sigmoid((edge-radial)*(65-60*fluff))
    light=(.92+.10*(-x-.4*y))[None,:,:]
    fur=base[:,None,None]*light+tex[None,:,:]
    if coat=='tabby':
        stripes=.5+.5*np.sin(31*x+3*np.sin(14*y))
        stripes*=sigmoid((np.abs(x)-.12)*30)
        fur-=.16*stripes[None,:,:]
        fur-=.08*(.5+.5*np.cos(34*y))[None,:,:]*sigmoid((-.15-y)*30)[None,:,:]
    if coat=='silver':
        fur*= (1-.33*sigmoid((radial-.64)*15))[None,:,:]
    paint(face,fur)
    # White blaze and patches.
    if j in [0,1,3,7] and (j!=1 or v%2==0):
        blaze=face*ell(rng.uniform(-.02,.02),-.10,.095,.48,25)
        paint(blaze,np.array([.87,.85,.79]))
    if j==0 and v%2:
        patch=face*ell(-.21,-.19,.23,.29,30)
        paint(patch,np.array([.33,.22,.16]))
    # Dark facial mask / colorpoint patches.
    if mask>0:
        a=face*ell(0,.12,hw*.88,hh*.60,20)*mask
        paint(a,np.array([.13,.105,.085]))
    if coat=='blacktan':
        for side in [-1,1]:
            paint(face*ell(side*.19,-.21,.085,.055,40),np.array([.62,.37,.15]))
            paint(face*ell(side*.18,.17,.11,.20,30),np.array([.53,.29,.10]))
    # Muzzle and cheeks.
    muzzlebase=base*1.08
    if j in [3,9,10,15,2]: muzzlebase=np.array([.19,.15,.12])
    if j in [0,1,7,8,13]: muzzlebase=np.array([.79,.76,.68])
    if kind=='cat':
        for side in [-1,1]: paint(ell(side*mw*.48,.17,mw*.60,ml,45),muzzlebase)
    else:
        paint(ell(0,.19,mw,ml,35),muzzlebase)
    # Eyes with lids, irises, pupils, and highlights.
    ey=-.10 if kind=='cat' else -.13
    ex=hw*.48
    for side in [-1,1]:
        ew=.068 if kind=='cat' else .062
        if j in [5,15]: ew=.075
        paint(ell(side*ex,ey,ew*1.32,.055,55),np.array([.11,.085,.065]),0)
        iris=np.array([.25,.45,.64]) if j==2 else np.array([.45,.43,.19]) if kind=='cat' else np.array([.25,.16,.09])
        paint(ell(side*ex,ey,ew*.68,.040,75),iris,0)
        paint(ell(side*ex,ey,.017 if kind=='cat' else .024,.032,75),np.array([.025,.025,.022]),0)
        paint(ell(side*ex-.016,ey-.014,.011,.011,85),np.array([.91,.91,.86]),0)
    # Nose and mouth.
    ny=.17 if kind=='cat' else .22
    nw=.060 if kind=='cat' else .095
    paint(ell(0,ny,nw,.046 if kind=='cat' else .060,80),np.array([.075,.060,.055]),0)
    paint(ell(-.018,ny-.019,nw*.35,.011,70),np.array([.27,.25,.23]),0)
    paint(ell(0,ny+.085,.014,.055,60),np.array([.12,.09,.075]),0)
    for side in [-1,1]:
        mouth=np.abs(y-(ny+.105-.24*np.abs(x)))<.008
        a=mouth*(np.abs(x)<mw*.75)*sigmoid((np.abs(x)-.02)*80)
        paint(a*.7,np.array([.14,.11,.09]),0)
    # Whiskers and muzzle texture.
    if kind=='cat':
        for side in [-1,1]:
            for k in [-1,0,1]:
                line=np.abs(y-(.20+k*.055+side*x*k*.10))<.004
                a=line*(side*x>mw*.4)*(side*x<hw*1.12)
                paint(a*.55,np.array([.78,.77,.72]),0)
    if j==15:
        for k in range(2):
            a=np.exp(-((y+.31+k*.055+1.4*x*x)/.009)**2)*np.exp(-(x/.23)**4)
            paint(a*.32,np.array([.20,.16,.12]),0)
    # Fixed nuisance variations, not selected using outputs.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(0,rng.uniform(.3,1.3),rng.uniform(.3,1.3)))
    im=im.reshape(3,64,2,64,2).mean((2,4))
    im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
    return (im-.5)/.25
imgs=np.stack([make(j,v) for v in range(16) for j in range(16)])
np.save('/work/portraits.npy',imgs.astype(np.float64))
for v in range(16):
    np.save(f'/work/portraits_{v:02d}.npy',imgs[v*16:(v+1)*16])
print('Prepared',imgs.shape,'range',imgs.min(),imgs.max())
