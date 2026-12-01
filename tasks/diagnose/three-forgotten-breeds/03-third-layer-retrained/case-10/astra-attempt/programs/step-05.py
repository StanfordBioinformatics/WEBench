# WHY: Build a fixed, non-adaptive synthetic probe battery using general breed appearance knowledge.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(193701)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale):
    t=gaussian_filter(rng.normal(size=(64,64)),scale)
    return t/(t.std()+1e-9)
def ellipse(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2
def tri(x,y,pts):
    signs=[]
    for k in range(3):
        a=np.array(pts[k]);b=np.array(pts[(k+1)%3])
        signs.append((x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]))
    return (np.minimum.reduce(signs)>=0)|(np.maximum.reduce(signs)<=0)
def paint(im,mask,col,texture=None):
    mask=np.clip(mask,0,1)
    c=np.asarray(col)[:,None,None]*np.ones((3,64,64))
    if texture is not None:c=c+texture[None]
    return im*(1-mask[None])+c*mask[None]
colors=[
[.55,.39,.29],[.66,.39,.18],[.65,.48,.27],[.43,.45,.48],
[.70,.49,.29],[.58,.59,.56],[.29,.21,.17],[.84,.82,.75],
[.58,.40,.23],[.72,.45,.23],[.87,.82,.71],[.89,.88,.83],
[.73,.42,.19],[.79,.73,.61],[.59,.50,.47],[.64,.44,.25]]
imgs=[];meta=[]
for variant in range(16):
  for j in range(16):
    cat=j in [2,3,5,13,14]
    rot=rng.uniform(-.18,.18);sz=rng.uniform(.85,1.25)
    x=(X*np.cos(rot)+Y*np.sin(rot)-rng.uniform(-.12,.12))/sz
    y=(-X*np.sin(rot)+Y*np.cos(rot)-rng.uniform(-.10,.12))/sz
    bg=np.array([.38,.40,.30]) if variant%2 else np.array([.55,.51,.46])
    bg=np.clip(bg+rng.normal(0,.12,3),.08,.9)
    im=np.clip(bg[:,None,None]+.13*field(7)[None]+.025*field(.4)[None],0,1)
    fur=.045*field(.45)+.035*field(2)+.035*field(5)
    col=np.clip(np.array(colors[j])+rng.normal(0,.035,3),.05,.95)
    if j in [7,8,9,11,15]:fur+=.025*field(.2)
    body=ellipse(x,y,0,.78,.62,.65)
    bm=np.clip((1-body)*10,0,1)
    im=paint(im,bm,col,fur-.05)
    rx=.43 if cat else (.43 if j in [4,9,12,15] else .52)
    ry=.47 if cat else .49
    # Ears: triangular for cats and spitz breeds, hanging for the others.
    pointed=cat or j in [4,9,11,12,15] or (j==0 and variant%2==0)
    earcol=col.copy()
    if j in [1,6,10,13]:earcol*=.4 if j!=6 else .8
    for sign in [-1,1]:
      if pointed:
        outer=tri(x,y,[(sign*.18,-.25),(sign*.47,-.75),(sign*.52,-.05)])
        inner=tri(x,y,[(sign*.28,-.27),(sign*.44,-.62),(sign*.45,-.12)])
        im=paint(im,gaussian_filter(outer.astype(float),.55),earcol,fur)
        im=paint(im,gaussian_filter(inner.astype(float),.5),earcol*.65+.08,fur*.4)
      else:
        em=np.clip((1-ellipse(x,y,sign*.46,-.02,.20,.42))*10,0,1)
        im=paint(im,em,earcol,fur)
    head=ellipse(x,y,0,-.04,rx,ry)
    hm=np.clip((1-head+.035*field(1))*10,0,1)
    shade=.045-.08*(x+.2)**2-.08*(y+.1)**2
    im=paint(im,hm,col,fur+shade)
    if j in [1,0,10,12]:
      blaze=np.exp(-(x/.12)**2)*np.exp(-((y-.10)/.55)**4)*hm
      im=paint(im,blaze*.9,[.87,.83,.74],fur)
    if j in [8,13]:
      face=np.clip((1-ellipse(x,y,0,.06,.34,.32))*6,0,1)*hm
      im=paint(im,face, col*(.32 if j==13 else .43),fur*.6)
    if j==10:
      for sign in [-1,1]:
        patch=np.clip((1-ellipse(x,y,sign*.28,-.13,.24,.31))*7,0,1)*hm
        im=paint(im,patch,[.35,.22,.12],fur)
    if j in [2,5]:
      dots=np.zeros((64,64))
      for k in range(35):
        cx,cy=rng.uniform(-.5,.5),rng.uniform(-.5,.5)
        dots=np.maximum(dots,np.exp(-ellipse(x,y,cx,cy,rng.uniform(.018,.045),rng.uniform(.025,.065))*2))
      im=paint(im,dots*.8*hm,col*.35,fur*.3)
      for k in range(3):
        stripe=np.exp(-((x-(k-1)*.10)/.025)**2)*np.exp(-((y+.32)/.13)**2)*hm
        im=paint(im,stripe*.7,col*.25)
    if j==6:
      dots=np.clip(field(.65)-.75,0,1)*bm*(1-hm)
      im=paint(im,bm*(1-hm),[.82,.81,.76],fur)
      im=paint(im,dots,[.28,.22,.18])
    if j==14:
      wrinkles=(np.sin(45*y+5*field(5))**8)*.13*hm
      im-=wrinkles[None]
    if j in [7,9,11,12,15]:
      cheek=np.clip((1-ellipse(x,y,0,.20,.35,.22))*6,0,1)*hm
      cheekcol=col*.95+.05 if j in [7,11] else np.minimum(col+.16, .95)
      im=paint(im,cheek*.7,cheekcol,fur)
    # Eyes, muzzle, nose, and mouth.
    for sign in [-1,1]:
      em=np.exp(-ellipse(x,y,sign*.205,-.13,.075,.045)*2)
      im=paint(im,em,[.055,.045,.03])
      iris=np.exp(-ellipse(x,y,sign*.205,-.13,.033,.032)*2)
      ec=[.20,.44,.56] if j==13 else ([.55,.48,.18] if cat else [.15,.10,.045])
      im=paint(im,iris,ec)
      pupil=np.exp(-ellipse(x,y,sign*.205,-.13,.011 if cat else .018,.026)*2)
      im=paint(im,pupil,[.02,.02,.02])
      glint=np.exp(-ellipse(x,y,sign*.205-.012,-.145,.008,.008)*2)
      im=paint(im,glint,[.95,.95,.90])
    muzzle=np.clip((1-ellipse(x,y,0,.18,.20 if cat else .26,.14 if cat else .20))*7,0,1)*hm
    mc=np.minimum(col+.10,.94)
    if j in [8,13]:mc=col*.35
    im=paint(im,muzzle*.7,mc,fur*.6)
    nose=np.clip((1-ellipse(x,y,0,.17,.07 if cat else .105,.045 if cat else .065))*9,0,1)
    im=paint(im,nose,[.10,.075,.065])
    mouth=np.exp(-((y-(.28+.14*np.abs(x))) /.012)**2)*np.exp(-(x/.15)**4)
    im=paint(im,mouth*.7,[.16,.12,.10])
    im=np.clip(im*(rng.uniform(.8,1.12))+rng.uniform(-.05,.05),0,1)
    im=np.stack([gaussian_filter(c,rng.uniform(.15,.65)) for c in im])
    imgs.append(((im-.5)/.25).astype(np.float32));meta.append([0,j,variant])
# Additional textures: varied spatial scales, animal-like palettes, and backgrounds.
for k in range(128):
    scale=[.35,.7,1.4,2.8,5.6,9,14,22][k%8]
    base=np.array(colors[(k//8)%16])
    common=field(scale)
    im=base[:,None,None]+rng.uniform(.08,.25)*common[None]
    im+=np.stack([.035*field(scale*1.5+.3) for _ in range(3)])
    im+=.025*field(.3)[None]
    imgs.append(((np.clip(im,0,1)-.5)/.25).astype(np.float32));meta.append([1,(k//8)%16,k%8])
imgs=np.stack(imgs);meta=np.array(meta)
np.save('/work/probe_meta.npy',meta)
for k in range(len(imgs)//16):
    np.save(f'/work/probes_{k:02d}.npy',imgs[k*16:(k+1)*16])
print('Fixed battery:',imgs.shape,'in 24 files; first 16 files are portraits, last 8 are textures.')
