# WHY: Construct an unlabeled, precommitted procedural gallery with more photographic texture and shading, for EXECUTE-only evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
rng=np.random.default_rng(3829164)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(s):
    a=gaussian_filter(rng.normal(size=(N,N)),s)
    return (a-a.mean())/(a.std()+1e-8)
def oval(cx,cy,sx,sy,soft=35):
    r=((X-cx)/sx)**2+((Y-cy)/sy)**2
    return expit((1-r)*soft),r
def triangle(points):
    p=np.array(points); area=np.cross(p[1]-p[0],p[2]-p[0])
    vals=[]
    for i in range(3):
        a=p[i]; b=p[(i+1)%3]
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))*np.sign(area)
        vals.append(v/(np.linalg.norm(b-a)+1e-8))
    return expit(np.minimum.reduce(vals)*110)
def blend(img,layer,mask):
    if np.ndim(layer)==1: layer=np.asarray(layer)[:,None,None]
    return img*(1-mask[None])+layer*mask[None]
images=[]; meta=[]
for shape in range(6):
 for coat in range(8):
  for rep in range(8):
    cat=shape<2
    cx=rng.uniform(-.07,.07); cy=rng.uniform(-.05,.05)
    sx=[.53,.62,.45,.57,.61,.58][shape]*rng.uniform(.93,1.06)
    sy=[.64,.59,.68,.66,.56,.66][shape]*rng.uniform(.93,1.06)
    u=(X-cx)/sx; v=(Y-cy)/sy
    low=noise(5); medium=noise(1.5); fine=noise(.45)
    # Direction-varying anisotropic strand texture.
    fh=noise((.4,2.5)); fv=noise((2.5,.4))
    angle=np.arctan2(v,u)
    fur=np.cos(angle)**2*fh+np.sin(angle)**2*fv
    rough=.045*fur+.025*medium+.012*fine
    if shape==5: rough*=1.7
    if coat==7: rough=.017*medium+.01*fine+.025*np.sin(25*v+2*low)
    bg=np.stack([noise(7) for _ in range(3)])*.07
    bgcol=np.array([[.25,.35,.16],[.4,.32,.22],[.5,.5,.5],[.65,.65,.6]])[rep%4]
    img=np.clip(bg+bgcol[:,None,None],0,1)
    palette=np.array([[.52,.31,.16],[.42,.44,.48],[.84,.82,.73],[.13,.12,.11],
                      [.76,.69,.54],[.68,.40,.20],[.48,.43,.35],[.67,.53,.47]])
    base=palette[coat]*rng.uniform(.84,1.13)
    albedo=np.broadcast_to(base[:,None,None],(3,N,N)).copy()
    if coat==3:
        tan=np.exp(-((u/.68)**2+((v-.5)/.45)**2)*2)
        for side in [-1,1]:
            tan+=.55*np.exp(-(((u-side*.47)/.3)**2+((v+.24)/.15)**2)*2)
        albedo=albedo*(1-np.minimum(tan,1))[None]+np.array([.52,.31,.15])[:,None,None]*np.minimum(tan,1)
    if coat==4:
        point=expit((.75-(u/.65)**2-((v-.17)/.72)**2)*8)
        albedo=albedo*(1-point)[None]+np.array([.19,.15,.13])[:,None,None]*point
    if coat==5:
        blaze=expit((rng.uniform(.10,.33)-np.abs(u+.06*low))*18)
        jaw=expit((v-.45)*12)
        white=np.maximum(blaze,jaw)
        albedo=albedo*(1-white)[None]+np.array([.88,.86,.8])[:,None,None]*white
        for side in [-1,1]:
            patch=np.exp(-(((u-side*.54)/.36)**2+((v+.17)/.4)**2)*1.5)
            albedo*=1-.7*patch[None]
    if coat==6:
        band=np.maximum(np.sin(20*u+2.3*low+.8*v),0)**2
        albedo*=1-.63*band[None]
    if coat in [0,1,2,6]:
        jaw=np.exp(-((u/.75)**2+((v-.57)/.42)**2)*2)*rng.uniform(.1,.65)
        albedo=albedo*(1-jaw)[None]+np.array([.83,.80,.73])[:,None,None]*jaw
    rr=u*u+v*v
    nz=np.sqrt(np.maximum(1-rr,0))
    light=np.clip(.44+.58*(-.22*u-.35*v+.88*nz),.25,1.1)
    texture=albedo*light[None]+rough[None]
    # Body/neck below the head.
    body,br=oval(cx,cy+.85,sx*.93,sy*.9)
    img=blend(img,albedo*.77+rough[None],body)
    # Ears are placed before the head surface.
    for side in [-1,1]:
        if shape in [0,1,2,5]:
            topy=cy-sy*rng.uniform(1.02,1.38)
            tx=cx+side*sx*rng.uniform(.62,.9)
            ear=triangle([(cx+side*sx*.35,cy-sy*.5),
                          (cx+side*sx*1.04,cy-sy*.5),(tx,topy)])
            ecolor=texture*(.7 if coat!=4 else .32)
            img=blend(img,ecolor,ear)
            inner=triangle([(cx+side*sx*.48,cy-sy*.59),
                           (cx+side*sx*.91,cy-sy*.59),(tx,topy+.13)])
            pink=np.array([.43,.28,.25]) if coat!=2 else np.array([.66,.51,.46])
            img=blend(img,pink,inner*.47)
        else:
            ear,er=oval(cx+side*sx*.92,cy+sy*.05,sx*.31,sy*.86,20)
            ecol=texture*(.6 if coat not in [2,7] else .85)
            img=blend(img,ecol,ear)
    edge=.018*low+.012*fur*(1 if shape!=5 else 3)
    head=expit((1-rr+edge)*45)
    img=blend(img,texture,head)
    # Raised muzzle, shaded cheeks and bridge.
    my=cy+sy*(.39 if cat else .43)
    mw=sx*(.42 if cat else [.42,.42,.35,.56,.6,.49][shape])
    mh=sy*(.25 if cat else .38)
    muzzle,mr=oval(cx,my,mw,mh,13)
    muzzlecol=albedo*(.92+.1*np.sqrt(np.maximum(1-mr,0)))[None]+rough[None]*.7
    if coat not in [3,4,7]: muzzlecol=muzzlecol*.72+np.array([.78,.74,.66])[:,None,None]*.28
    img=blend(img,muzzlecol,muzzle*.75)
    # Eyes with dark lids, colored irises, pupils and small highlights.
    ey=cy-sy*.11; sep=sx*rng.uniform(.40,.49)
    ew=sx*(.24 if cat else .19); eh=sy*(.12 if cat else .105)
    for side in [-1,1]:
        ex=cx+side*sep
        eye,er=oval(ex,ey,ew,eh,23)
        img=blend(img,np.array([.035,.03,.025]),eye)
        iris,ir=oval(ex,ey,ew*.57,eh*.88,30)
        iriscol=np.array([[.54,.49,.23],[.3,.45,.51],[.34,.25,.12],[.56,.53,.34]])[(rep+coat)%4]
        radial=np.sqrt(np.maximum(ir,0))
        iristex=iriscol[:,None,None]*(.8+.22*np.sin(radial*18))[None]+fine[None]*.012
        img=blend(img,iristex,iris*eye)
        pupil,_=oval(ex,ey,ew*(.11 if cat else .32),eh*.68,30)
        img=blend(img,np.array([.012,.012,.012]),pupil*eye)
        shine,_=oval(ex-ew*.15,ey-eh*.22,ew*.12,eh*.18,30)
        img=blend(img,np.array([.9,.93,.93]),shine*.9)
    # Nose and mouth.
    ny=my+mh*(.0 if cat else .02)
    nw=mw*(.30 if cat else .43); nh=mh*(.25 if cat else .31)
    if cat:
        nose=triangle([(cx-nw,ny-nh*.6),(cx+nw,ny-nh*.6),(cx,ny+nh)])
        nc=np.array([.24,.13,.12]) if coat in [0,2,6,7] else np.array([.045,.035,.03])
    else:
        nose,_=oval(cx,ny,nw,nh,26); nc=np.array([.04,.035,.032])
    nosetex=nc[:,None,None]+.025*fine[None]+.022*np.exp(-((X-cx+nw*.3)/nw)**2)[None]
    img=blend(img,nosetex,nose)
    stem=np.exp(-((X-cx)/.009)**2)*expit((Y-ny)*90)*expit((ny+mh*.43-Y)*90)
    curve=ny+mh*.43-.18*mh*(np.abs(X-cx)/(mw+.001))**.6
    mouth=np.exp(-((Y-curve)/.009)**2)*np.exp(-((X-cx)/(mw*.75))**6)
    img=blend(img,np.array([.09,.065,.05]),np.maximum(stem*.65,mouth*.5))
    # Fine whisker-like lines are generic, not class targets.
    if cat and rep%2==0:
        for side in [-1,1]:
            for a in [-.1,.05,.18]:
                line=my+mh*.35+a+(X-cx)*side*rng.uniform(-.15,.15)
                m=np.exp(-((Y-line)/.004)**2)*expit((side*(X-cx)-mw*.4)*80)*expit((sx*1.1-side*(X-cx))*50)
                img=blend(img,np.array([.7,.68,.63]),m*.45)
    img=np.clip(img*rng.uniform(.86,1.1)+rng.normal(0,.006,(3,N,N)),0,1)
    small=img.reshape(3,64,2,64,2).mean((2,4))
    images.append((small-.5)/.25); meta.append((shape,coat,rep))
images=np.asarray(images,dtype=np.float64); meta=np.array(meta)
# Interleave geometries and coats in each batch.
order=np.random.default_rng(73201).permutation(len(images))
images=images[order]; meta=meta[order]
np.save('/work/rendered.npy',images); np.save('/work/rendered_meta.npy',meta)
for b in range(24): np.save(f'/work/rendered_{b:02d}.npy',images[b*16:(b+1)*16])
print('Saved fixed rendered gallery:',images.shape,'range',images.min(),images.max())
