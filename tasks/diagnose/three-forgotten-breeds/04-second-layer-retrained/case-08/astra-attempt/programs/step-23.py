# WHY: Create a fixed full-body probe family using geometry, coat patterns and existing drawings, with no network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(7302026)
por=np.load("/work/portraits.npy")
pal=np.load("/work/palettes.npy")
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
cats={0,3,7,8,10,11,12,13}
base=np.array([
 [.57,.35,.18],[.78,.63,.45],[.59,.36,.18],[.57,.58,.54],
 [.65,.40,.19],[.91,.89,.82],[.91,.89,.83],[.45,.39,.29],
 [.85,.80,.69],[.73,.61,.41],[.87,.85,.78],[.40,.45,.48],
 [.81,.75,.61],[.69,.56,.52],[.77,.65,.45],[.35,.35,.34]])
bank=[]
for v in range(10):
  for j in range(16):
    cat=j in cats
    def field(sig):
        a=gaussian_filter(rng.normal(size=(64,64)),sig)
        return (a-a.mean())/(a.std()+1e-8)
    nf,nm,nc=field(.55),field(2),field(8)
    bg=np.array([[.42,.49,.32],[.65,.58,.48],[.36,.38,.40],
                 [.72,.71,.65],[.46,.37,.29]])[v%5]
    img=bg+nc[...,None]*.045+nm[...,None]*.012
    ground=1/(1+np.exp(-25*(Y-.52)))
    img=img*(1-ground[...,None])+(bg*.85+nf[...,None]*.018)*ground[...,None]
    # Ground-contact shadow.
    shadow=np.exp(-((X-.05)/.82)**2-((Y-.80)/.085)**2)
    img*=1-.30*shadow[...,None]
    long=j in {4,5,6,7,8,10,14,15}
    rough=.055 if long else .018
    col=base[j]*rng.uniform(.93,1.07)
    # Choose body pose and head placement independently of output scores.
    side=v%2==0
    cx,cy=(.15,.32) if side else (0.,.29)
    rx,ry=(.64,.29) if side else (.39,.49)
    hx,hy=(-.43,-.24) if side else (0.,-.38)
    hs=.53 if side else .63
    def ell(cx,cy,rx,ry,fur=True):
        d=((X-cx)/rx)**2+((Y-cy)/ry)**2
        d+=rough*nm if fur else 0
        return 1/(1+np.exp(np.clip(60*(d-1),-60,60)))
    def put(mask,color,shade=1):
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(64,64,3)).copy()
        c=c*shade+(nf*.014+nm*.021)[...,None]
        img[:]=img*(1-mask[...,None])+c*mask[...,None]
    # Tail, represented by a curved tube; points and rings depend on coat.
    if cat:
        tailcol=col*.8
        if j in {10,12}: tailcol=np.array([.26,.24,.22])
        for t in np.linspace(0,1,50):
            tx=.63+.13*np.sin(t*np.pi*.9)
            ty=.30-.80*t+.10*np.sin(t*4)
            put(ell(tx,ty,.065 if not long else .10,.07),tailcol*(.78 if (j in {3,7} and int(t*12)%2) else 1))
    elif j not in {2,9}:
        for t in np.linspace(0,1,30):
            put(ell(.64+.19*t,.26-.32*t,.065,.065),col*.8)
    elif j==9:
        for t in np.linspace(0,2*np.pi,35):
            put(ell(.65+.10*np.cos(t),.18+.10*np.sin(t),.05,.05),col*.85)
    # Four legs in side view, two prominent forelegs in front view.
    legs=[-.35,-.12,.39,.60] if side else [-.23,.23]
    legcol=col.copy()
    if j in {10,12}: legcol=np.array([.30,.28,.26])
    if j in {1,6}: legcol=np.array([.88,.86,.79])
    if j==15: legcol=np.array([.69,.46,.24])
    for k,lx in enumerate(legs):
        width=.075 if cat else .095
        if long: width*=1.35
        leg=ell(lx,.58,width,.27)
        put(leg,legcol,1 if k%2 else .84)
        put(ell(lx-.015,.78,width*1.25,.06),legcol,.90)
    body=ell(cx,cy,rx,ry)
    radial=np.sqrt(np.maximum(0,1-((X-cx)/rx)**2-((Y-cy)/ry)**2))
    shade=(.73+.30*radial-.06*X)[...,None]
    coat=np.broadcast_to(col,(64,64,3)).copy()
    if j in {1,6,15}:
        saddle=1/(1+np.exp(np.clip(20*(Y-.30+.07*nm),-60,60)))
        dark=np.array([.11,.10,.08]) if j!=15 else np.array([.25,.27,.29])
        coat=coat*(1-saddle[...,None])+dark*saddle[...,None]
    if j in {3,7}:
        if j==3:
            spot=(np.sin(23*X+nm*.5)*np.sin(27*Y+nc*.5)>.50).astype(float)
            spot=gaussian_filter(spot,.35)
        else:
            spot=np.maximum(0,np.sin(25*X+3*np.sin(10*Y)+.5*nm)-.1)
        coat*=1-.55*spot[...,None]
    if j==13:
        wrinkle=np.maximum(0,np.cos(34*Y+3*np.sin(6*X)))**12
        coat*=1-.12*wrinkle[...,None]
    if long:
        hair=np.sin(50*Y+7*nm)*.022
        coat+=hair[...,None]
    put(body,coat,shade)
    if j in {1,2,5,6,10}:
        put(ell(hx+.05,.24,.20,.32)*body,np.minimum(col+.17,1),.95)
    # Reuse a prebuilt face at a new fixed scale and position, not selected by behavior.
    pv=[0,1,3,4,6,7,9,10,12,13][v]
    face=(por[pv*16+j].transpose(1,2,0)*.25+.5)
    # Map the source's central face into the new composition.
    sx=(X-hx)/hs
    sy=(Y-hy)/hs-.08
    coords=np.array([(sy+1)*31.5,(sx+1)*31.5])
    sampled=np.stack([map_coordinates(face[:,:,c],coords,order=1,mode="nearest") for c in range(3)],-1)
    alpha=1/(1+np.exp(np.clip(30*((sx/.72)**2+((sy+.11)/.89)**2-1),-60,60)))
    alpha*=1/(1+np.exp(np.clip(35*(sy-.50),-60,60)))
    img=img*(1-alpha[...,None])+sampled*alpha[...,None]
    img=gaussian_filter(img,(.25+.09*(v%4),.25+.09*(v%4),0))
    if v%3==2: img=img[:,::-1]
    img=np.clip(img,0,1)
    bank.append(((img.transpose(2,0,1)-.5)/.25).astype(np.float32))
bank=np.stack(bank)
np.save("/work/fullbody.npy",bank)
for b in range(10): np.save(f"/work/probes/body_{b:02}.npy",bank[16*b:16*(b+1)])
print("Saved fixed full-body bank",bank.shape)
