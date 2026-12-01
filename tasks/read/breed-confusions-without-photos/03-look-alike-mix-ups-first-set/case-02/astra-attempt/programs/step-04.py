# WHY: Prebuild candidate answers and synthetic probes from the public cycle law and breed descriptions, without network evaluation or behavioral fitting.
import numpy as np, os, json
from scipy.ndimage import gaussian_filter, zoom
os.makedirs("/work/probes",exist_ok=True)
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
# Fixed candidates: cat pairs (0,3),(5,6); dog pairs (1,7),(2,4), or either orientation of the indicated four-cycle.
dogs=[]
for a,b in [(0,0),(1,0),(0,1),(1,1)]:
    p=np.arange(8)
    if a: p[1],p[7]=7,1
    if b: p[2],p[4]=4,2
    dogs.append(p)
for cyc in [[1,2,4,7],[1,7,4,2]]:
    p=np.arange(8)
    for x,y in zip(cyc,cyc[1:]+cyc[:1]): p[x]=y
    dogs.append(p)
maps=[]; desc=[]
for a,b in [(0,0),(1,0),(0,1),(1,1)]:
    for d,p0 in enumerate(dogs):
        p=p0.copy()
        if a:p[0],p[3]=3,0
        if b:p[5],p[6]=6,5
        maps.append(p); desc.append([a,b,d])
maps=np.array(maps)
np.savez("/work/fixed_candidates.npz",maps=maps,S=np.eye(8)[maps],description=np.array(desc))
print("Fixed candidate maps:\n",maps)
# All image choices below depend only on breed knowledge and a fixed random stream.
N=192
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/3; Y=(Y+.5)/3
def smoothnoise(rng,scale):
    z=rng.normal(size=(max(3,scale),max(3,scale)))
    z=zoom(z,(N/z.shape[0],N/z.shape[1]),order=1)[:N,:N]
    z=gaussian_filter(z,.5)
    return z/(z.std()+1e-9)
def render(j,v):
    rng=np.random.default_rng(77119+v*101+j*100003)
    common=np.random.default_rng(99173+v*239)
    bgmode=v%4
    bgcols=[([100,124,76],[157,145,102]),([151,139,121],[109,91,73]),
            ([121,139,146],[159,154,138]),([175,170,161],[125,117,110])]
    top,bot=map(np.array,bgcols[bgmode])
    t=np.clip((Y-12)/52,0,1)[...,None]
    img=top*(1-t)+bot*t
    bgn=smoothnoise(common,8)*9+smoothnoise(common,24)*3
    img=img+bgn[...,None]
    for k in range(8):
        cx,cy=common.uniform(-10,74,2); sx,sy=common.uniform(4,18,2)
        a=np.exp(-((X-cx)/sx)**2-((Y-cy)/sy)**2)*common.uniform(.03,.25)
        col=common.uniform(50,210,3)
        img=img*(1-a[...,None])+col*a[...,None]
    # Three predetermined composition families: portrait, body, tighter portrait.
    family=v//32
    scale=common.uniform(.86,1.14)*([1.,.77,1.22][family])
    hx=32+common.uniform(-4,4)
    hy=common.uniform(25,31) if family!=1 else common.uniform(20,25)
    yaw=common.uniform(-.27,.27)
    if v%8==7:yaw*=2
    # width, height, fluff and coat palette
    spec=[
        (13.5,14.0,.62,[214,202,180],[68,48,38]),
        (11.5,12.5,.05,[175,123,72],[73,48,29]),
        (14.0,12.0,.65,[228,225,215],[29,27,25]),
        (16.0,14.0,1.0,[217,213,201],[155,147,131]),
        (15.0,14.0,1.0,[194,126,49],[125,76,28]),
        (14.0,14.5,.74,[231,226,213],[91,74,62]),
        (11.2,13.2,.05,[193,177,144],[57,40,31]),
        (12.4,13.0,.72,[166,117,65],[50,52,53])
    ]
    wx,wy,fluff,base,dark=spec[j]
    wx*=scale*common.uniform(.94,1.06); wy*=scale
    base=np.array(base,dtype=float); dark=np.array(dark,dtype=float)
    coat=rng.random()
    if j==3:
        palettes=[[227,224,215],[152,155,153],[200,160,109],[70,69,65],[196,183,166]]
        base=np.array(palettes[min(int(coat*5),4)],float); dark=base*.69
    if j==4 and coat>.67:
        base=np.array([226,211,176] if coat<.90 else [135,111,81],float); dark=base*.60
    if j==1:
        if coat>.80:base=np.array([57,48,39.]); dark=np.array([153,104,59.])
        elif coat>.62:base=np.array([222,207,180.]); dark=np.array([154,108,68.])
    if j in [0,5,6] and coat>.67:
        dark=np.array([108,103,96.]); base=base+np.array([1,2,7])
    coarse=smoothnoise(rng,18); fine=smoothnoise(rng,90)
    phase=rng.uniform(0,6.28,4)
    def paint(alpha,col,tex=0):
        nonlocal img
        alpha=np.clip(alpha,0,1)[...,None]
        c=np.asarray(col)
        if c.ndim==1:c=c[None,None,:]
        if tex:c=c+(coarse*tex+fine*tex*.45)[...,None]
        img=img*(1-alpha)+c*alpha
    def ellipse(cx,cy,rx,ry,col,fl=0,texture=3,shine=True):
        dx=(X-cx)/rx; dy=(Y-cy)/ry
        th=np.arctan2(dy,dx); r=np.sqrt(dx*dx+dy*dy)
        fuzz=fl*(.025*np.sin(th*35+phase[0])+.016*np.sin(th*71+phase[1])+.018*coarse)
        alpha=np.clip((1+fuzz-r)*min(rx,ry)*3+.5,0,1)
        c=np.broadcast_to(np.asarray(col),img.shape).copy()
        if shine:
            shade=1+.09*(-dx)-.13*dy-.12*np.clip(r,0,1)**2
            c=c*shade[...,None]
        paint(alpha,c,texture)
        return alpha
    def triangle(pts,col,texture=2):
        (ax,ay),(bx,by),(cx,cy)=pts
        den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        aa=((by-cy)*(X-cx)+(cx-bx)*(Y-cy))/den
        bb=((cy-ay)*(X-cx)+(ax-cx)*(Y-cy))/den
        cc=1-aa-bb
        alpha=np.clip(np.minimum(np.minimum(aa,bb),cc)*25+.5,0,1)
        paint(alpha,col,texture)
    # Shoulders, body, paws and (for cats) pale bib.
    bodycol=base.copy()
    if j==7:bodycol=np.array([66,67,66.])
    by=hy+wy*1.45
    ellipse(hx,by,wx*1.11,wy*1.65,bodycol,fluff,5)
    if j in [0,2,5,6]:
        ellipse(hx,by+2*scale,wx*.64,wy*1.12,base+np.array([8,7,5]),fluff,4)
    if family==1:
        for s in [-1,1]:
            pawcol=np.array([229,224,211]) if j in [0,5] else base
            ellipse(hx+s*wx*.57,by+wy*1.23,wx*.34,wy*.45,pawcol,fluff,3)
    # Ears behind the head.
    for s in [-1,1]:
        ex=hx+s*wx*.72
        if j==2:
            ellipse(hx+s*wx*.92,hy-wy*.03,wx*.43,wy*.98,dark,.9,5)
        else:
            height={0:1.0,1:1.5,3:.60,4:.66,5:.90,6:1.25,7:1.05}[j]
            tip=(hx+s*wx*.87,hy-wy*(.62+height*.74))
            outer=[(hx+s*wx*.24,hy-wy*.46),(hx+s*wx*1.09,hy-wy*.36),tip]
            ec=dark if j in [0,5,6] else base*.85
            triangle(outer,ec,3)
            inner=[(hx+s*wx*.45,hy-wy*.57),(hx+s*wx*.91,hy-wy*.51),
                   (tip[0],tip[1]+wy*.25)]
            ic=np.array([143,102,91]) if j not in [0,5,6] else dark*.74
            triangle(inner,ic,2)
    dx=(X-hx)/wx; dy=(Y-hy)/wy
    # Breed-specific facial coat fields.
    face=np.broadcast_to(base,img.shape).copy()
    if j in [0,5,6]:
        mask=np.exp(-((dx/(.78 if j!=6 else .95))**4+((dy-.11)/.94)**4))
        face=face*(1-mask[...,None])+dark*mask[...,None]
        if j==5 and coat<.72:
            width=np.clip(.13+(dy+.25)*.57,.01,.90)
            white=np.clip((width-np.abs(dx-yaw*.15))*20+.5,0,1)
            white*=np.clip((dy+.38)*12,0,1)
            face=face*(1-white[...,None])+(base+7)*white[...,None]
    if j==2:
        side=np.clip((np.abs(dx)-(.17+.11*np.maximum(dy,0)))*12,0,1)
        face=face*(1-side[...,None])+dark*side[...,None]
    if j==1 and .5<coat<.8:
        blaze=np.clip((.17+.2*np.maximum(dy,0)-np.abs(dx))*15,0,1)
        face=face*(1-blaze[...,None])+np.array([229,220,200])*blaze[...,None]
    if j==7:
        cap=np.clip((-dy-.34)*4,0,1)*.65
        face=face*(1-cap[...,None])+dark*cap[...,None]
    ellipse(hx,hy,wx,wy,face,fluff,4+fluff*3)
    # Muzzle: broad and flat for Chin/Persian, pointed otherwise.
    short=j in [2,3]
    mx=hx+yaw*wx*.50; my=hy+wy*(.29 if short else .43)
    muzzlecol=(base*.94+dark*.06)
    if j in [0,6]:muzzlecol=dark*1.05
    if j==5:muzzlecol=base if coat<.72 else dark*1.1
    if j==2:muzzlecol=np.array([223,219,208.])
    if j==4:muzzlecol=base*1.08
    for s in [-1,1]:
        ellipse(mx+s*wx*.155,my,wx*(.25 if short else .28),wy*.22,muzzlecol,fluff*.18,2)
    # Eyes with dark rims, irises, pupils, and tiny highlights.
    for s in [-1,1]:
        ex=hx+s*wx*(.39 if short else .38)+yaw*wx*.16
        ey=hy-wy*(.045 if short else .095)
        erx=wx*({1:.16,2:.17,3:.16}.get(j,.135))
        ery=wy*({1:.155,2:.15,3:.135}.get(j,.105))
        ellipse(ex,ey,erx*1.20,ery*1.15,[31,25,22],0,.2,False)
        iris=np.array([83,132,152]) if j in [0,5,6] else np.array([128,101,57])
        if j in [1,2,4,7]:iris=np.array([79,57,34])
        ellipse(ex,ey,erx*.86,ery*.86,iris,0,.3,False)
        ellipse(ex+yaw*.5,ey,erx*(.25 if j in [0,3,5,6] else .63),ery*.84,[13,15,14],0,0,False)
        ellipse(ex-erx*.24,ey-ery*.30,erx*.20,ery*.20,[224,226,217],0,0,False)
    # Nose and restrained mouth.
    ny=my-wy*.065; nw=wx*(.15 if j in [1,2,4,7] else .11)
    nosecol=[32,26,24] if j not in [3,5] else [119,86,79]
    triangle([(mx-nw,ny-wy*.045),(mx+nw,ny-wy*.045),(mx,ny+wy*.09)],nosecol,0)
    line=np.exp(-((X-mx)/(.20*scale+.1))**2)*np.clip((Y-ny)/2,0,1)*np.clip((my+wy*.16-Y)/2,0,1)
    paint(line*.65,[46,36,31],0)
    # Sparse whiskers, not a learned or output-dependent detail.
    if j in [0,3,5,6]:
        for s in [-1,1]:
            for k in [-1,0,1]:
                xx=(X-mx)*s
                yy=my+wy*.08+k*wy*.07+(xx-wx*.3)*k*.10
                al=np.exp(-((Y-yy)/.15)**2)*np.clip((xx-wx*.23)/2,0,1)*np.clip((wx*1.05-xx)/2,0,1)
                paint(al*.45,[218,214,201],0)
    # Fixed sensor-like blur, exposure and noise.
    img=gaussian_filter(img,(common.uniform(.25,.65),common.uniform(.25,.65),0))
    img=img*common.uniform(.88,1.10)+common.uniform(-5,5)
    img+=rng.normal(0,1.4,img.shape)
    img=img.reshape(64,3,64,3,3).mean(axis=(1,3))
    return np.clip(img,0,255).astype(np.float32)
allx=[]
for v in range(96):
    for j in range(8):
        rgb=render(j,v)
        allx.append(((rgb/255-.5)/.25).transpose(2,0,1))
allx=np.array(allx,dtype=np.float32)
np.save("/work/probes/all.npy",allx)
for k in range(48):
    np.save(f"/work/probes/batch{k:02d}.npy",allx[k*16:(k+1)*16].reshape(16,-1))
np.save("/work/probes/meta.npy",np.array([[v,j] for v in range(96) for j in range(8)]))
# Verify generated inputs, not network behavior, by luminance thumbnails.
chars=" .:-=+*#%@"
for j in range(8):
    a=(allx[j].transpose(1,2,0)*.25+.5).mean(axis=2)
    a=a.reshape(32,2,32,2).mean(axis=(1,3))
    print("\n",names[j])
    for row in a:print("".join(chars[min(9,max(0,int(z*10)))] for z in row))
print("Input bank",allx.shape,"range",float(allx.min()),float(allx.max()))
