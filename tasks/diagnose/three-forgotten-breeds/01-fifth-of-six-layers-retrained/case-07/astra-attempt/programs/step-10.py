# WHY: Construct a fixed unlabeled synthetic probe bank for EXECUTE; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(611032)
H=64; yy,xx=np.mgrid[:H,:H]; x=(xx-31.5)/31.5; y=(yy-31.5)/31.5
palettes=np.array([
 [.83,.78,.65],[.58,.34,.16],[.46,.49,.52],[.76,.60,.39],
 [.67,.68,.65],[.62,.35,.15],[.88,.86,.79],[.91,.90,.85],
 [.33,.28,.22],[.58,.38,.20],[.13,.11,.10],[.72,.59,.42],
 [.94,.93,.89],[.13,.14,.14],[.70,.54,.47],[.75,.64,.43]])
def field(sigma):
    a=gaussian_filter(rng.normal(size=(64,64)),sigma)
    return (a-a.mean())/(a.std()+1e-9)
imgs=[]; types=[]
# 64 multiscale color/texture fields, varying spatial scale independently of network behavior.
for i in range(64):
    scale=[.5,1,2,4,8,12,16,24][i//8]
    a=np.stack([field(scale) for _ in range(3)],axis=2)
    base=palettes[i%16]
    rgb=base+.13*a+.04*field(1)[:,:,None]
    imgs.append(np.moveaxis((np.clip(rgb,0,1)-.5)/.25,2,0));types.append(0)
# 64 textured foreground shapes with spots, stripes and color patches.
for i in range(64):
    base=palettes[i%16]
    bg=np.array([.36,.40,.29])+.10*np.stack([field(7) for _ in range(3)],2)
    shape=((x/(.55+rng.uniform(-.1,.1)))**2+((y-.08)/.75)**2<1)
    coat=np.broadcast_to(base,(64,64,3)).copy()
    t=field([.7,1.3,2.5,4][i//16])
    pattern=np.tanh(t*2)
    coat+=.12*pattern[:,:,None]+.035*field(.6)[:,:,None]
    rgb=np.where(shape[:,:,None],coat,bg)
    imgs.append(np.moveaxis((np.clip(rgb,0,1)-.5)/.25,2,0));types.append(1)
# 128 procedural faces; geometry, coloring and texture are crossed rather than assigned breed labels.
for i in range(128):
    base=palettes[i%16]; v=i//16
    cx=rng.uniform(-.08,.08); cy=rng.uniform(-.04,.06)
    X=x-cx; Y=y-cy
    bg=np.array([.36,.40,.31])+.08*np.stack([field(8) for _ in range(3)],2)
    coat=np.broadcast_to(base,(64,64,3)).copy()
    texture=field([.6,1,1.7,3][v%4])
    coat+=.045*texture[:,:,None]+.045*field(6)[:,:,None]
    if v in [2,6]:
        coat-=.18*(field(1.4)>1)[:,:,None]
    if v in [3,7]:
        coat-=.11*(np.sin(22*X+field(5))>.65)[:,:,None]
    shag=.03*field(1.2) if v%2 else 0
    face=(X/(.52+shag))**2+((Y+.02)/(.64+shag))**2<1
    if v%4 in [0,1]:
        ears=(np.abs(X)>.25)&(np.abs(X)<.54)&(Y<-.36)&(Y>-.92+1.4*np.abs(np.abs(X)-.39))
    else:
        ears=((np.abs(X)-.5)/.18)**2+((Y+.05)/.5)**2<1
    body=(X/.7)**2+((Y-.83)/.65)**2<1
    obj=face|ears|body
    rgb=np.where(obj[:,:,None],coat,bg)
    mask=((X/.34)**2+((Y-.22)/.29)**2<1)
    if i%4==0: rgb[mask]*=.25
    elif i%4==1: rgb[mask]=.7*rgb[mask]+.3
    # Snout and two eyes, with slight random geometric variations.
    sep=.21+rng.uniform(-.025,.025); eye_y=-.12
    for side in [-1,1]:
        eye=((X-side*sep)/.072)**2+((Y-eye_y)/.052)**2<1
        iris=((X-side*sep)/.042)**2+((Y-eye_y)/.048)**2<1
        rgb[eye]=np.array([.56,.48,.25])
        rgb[iris]=.025
        glint=((X-side*sep+.013)/.013)**2+((Y-eye_y+.015)/.012)**2<1
        rgb[glint]=.85
    nose=(np.abs(X)<(.085-(Y-.24)*.55))&(Y>.20)&(Y<.33)
    rgb[nose]=np.array([.06,.045,.04])
    mouth=(np.abs(Y-(.39+.16*np.abs(X)))<.012)&(np.abs(X)<.19)
    rgb[mouth]*=.22
    rgb=gaussian_filter(rgb,(.4,.4,0))
    imgs.append(np.moveaxis((np.clip(rgb,0,1)-.5)/.25,2,0));types.append(2)
imgs=np.asarray(imgs,dtype=np.float64)
np.save('/work/probes.npy',imgs);np.save('/work/probe_types.npy',types)
for k in range(16):
    np.save(f'/work/probe_{k:02}.npy',imgs[16*k:16*(k+1)])
print("Saved",imgs.shape,"range",imgs.min(),imgs.max(),"16 batches fixed before evaluation.")
