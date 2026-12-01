# WHY: Build 16 realistic-ish cartoon "pet" images (front view) with breed-typical base colour,
# fur texture (smooth/plush/fluffy/wavy), markings (points, white gloves, urajiro, mask, spots,
# brindle, ticking), and eye colours, plus controls. Known units 0(Birman),3(Ragdoll),5(GSP)
# act as calibration: if their probes maximally excite those units, the method is trustworthy.
import numpy as np
from scipy.ndimage import gaussian_filter

H=W=64
def emask(cy,cx,ry,rx):
    hh,ww=np.mgrid[0:H,0:W]
    return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def tmask(p1,p2,p3):
    hh,ww=np.mgrid[0:H,0:W]
    P=np.stack([hh.ravel(),ww.ravel()],1).astype(float)
    p1,p2,p3=map(lambda p:np.array(p,float),(p1,p2,p3))
    v0,v1,v2=p3-p1,p2-p1,P-p1
    d00=v0@v0;d01=v0@v1;d11=v1@v1;den=d00*d11-d01*d01
    u=(d11*(v2@v0)-d01*(v2@v1))/den; v=(d00*(v2@v1)-d01*(v2@v0))/den
    return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def paint(img,mask,color):
    img[mask]=np.array(color,float)

def make_animal(rng,spec):
    bg=np.zeros((H,W,3))
    nbg=gaussian_filter(rng.normal(0,1,(H,W)),2); nbg/=nbg.std()
    for c in range(3): bg[:,:,c]=spec.get('bg',(208,203,197))[c]+nbg*5
    img=bg.copy()
    slim=spec.get('slim',1.0); headr=spec.get('headr',9.5)
    body=emask(41,32,15,13*slim)
    head=emask(24,32,headr,headr)
    leg1=(np.mgrid[0:H,0:W][0]>=50)&(np.mgrid[0:H,0:W][0]<=61)&(abs(np.mgrid[0:H,0:W][1]-27)<=3)
    leg2=(np.mgrid[0:H,0:W][0]>=50)&(np.mgrid[0:H,0:W][0]<=61)&(abs(np.mgrid[0:H,0:W][1]-37)<=3)
    if spec.get('ear_type','tri')=='tri':
        ear=tmask((15,25),(13,12),(21,21))|tmask((15,39),(13,52),(21,43))
    else:
        ear=emask(26,20,8,3.5)|emask(26,44,8,3.5)
    animal=body|head|leg1|leg2|ear
    # base coat + fur noise
    base=np.array(spec['base'],float)
    f=spec.get('fluff',(0.8,0.6))
    n1=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n1/=n1.std()
    n2=gaussian_filter(rng.normal(0,1,(H,W)),3.0); n2/=n2.std()
    delta=n1*14*f[0]+n2*11*f[1]
    coat=np.tile(base,(H,W,1))+delta[:,:,None]
    for c in range(3): img[:,:,c]=np.where(animal,coat[:,:,c],img[:,:,c])
    # markings
    if spec.get('ears'): paint(img,ear&animal,spec['ears'])
    if spec.get('maskcol'):
        m=emask(24,32,7,7.5)&head
        paint(img,m,spec['maskcol'])
    if spec.get('muzzle'): paint(img,emask(27,32,4.5,5.0)&head,spec['muzzle'])
    if spec.get('chest'): paint(img,emask(45,32,9,7)&body,spec['chest'])
    if spec.get('belly'): paint(img,emask(49,32,7,10*slim)&body,spec['belly'])
    if spec.get('cheeks'):
        paint(img,emask(22,26,4.5,5)&head,spec['cheeks']); paint(img,emask(22,38,4.5,5)&head,spec['cheeks'])
    if spec.get('gloves'):
        paint(img,leg1&(np.mgrid[0:H,0:W][0]>=56),(250,250,250))
        paint(img,leg2&(np.mgrid[0:H,0:W][0]>=56),(250,250,250))
    if spec.get('spots'):
        for _ in range(14):
            cy,cx=rng.integers(30,52),rng.integers(20,45)
            r=rng.uniform(1.5,3.2)
            m=emask(cy,cx,r,r*1.3)&(body|head)
            paint(img,m,spec['spots'])
    if spec.get('brindle'):
        hh,ww=np.mgrid[0:H,0:W]
        stripes=((ww-24-5*np.sin(hh/7.0))%9)<3.2
        paint(img,stripes&(body|head),spec['brindle'])
    if spec.get('ticking'):
        tn=gaussian_filter(rng.normal(0,1,(H,W)),0.6); tn/=tn.std()
        paint(img,(tn>0.55)&body&~emask(45,32,9,7),spec['ticking'])
        paint(img,emask(38,22,6,7)&body,spec['ticking'])
    if spec.get('forehead_M'):
        paint(img,(abs(np.mgrid[0:H,0:W][1]-32)<1)&(np.mgrid[0:H,0:W][0]>=14)&(np.mgrid[0:H,0:W][0]<=18)&head,spec['forehead_M'])
    # eyes & nose
    ey=spec.get('eyes',(60,60,60))
    paint(img,emask(22,27,1.7,1.7),ey); paint(img,emask(22,37,1.7,1.7),ey)
    paint(img,emask(28,32,1.3,1.3),(40,35,35))
    img=gaussian_filter(img,spec.get('blur',0.5))
    return np.clip(img,0,255)

CREAM=(240,228,205); SEAL=(58,42,34); WHEAT=(205,175,118); LGREY=(120,130,145)
SPECS={
 'siamese': dict(base=CREAM,maskcol=SEAL,ears=SEAL,muzzle=SEAL,eyes=(105,150,205),blur=0.35,fluff=(0.5,0.25),slim=0.85,
                 gloves=False),
 'birman': dict(base=(242,232,210),maskcol=(62,46,37),ears=(62,46,37),muzzle=(62,46,37),eyes=(105,150,205),blur=0.7,fluff=(0.9,0.7),gloves=True),
 'ragdoll': dict(base=(247,240,226),maskcol=(128,110,98),ears=(128,110,98),muzzle=(140,120,105),eyes=(105,150,205),blur=0.9,fluff=(1.1,1.0)),
 'bsh': dict(base=LGREY,headr=10.5,eyes=(205,120,40),blur=0.55,fluff=(1.3,0.5)),
 'rblue': dict(base=(108,118,133),slim=0.85,eyes=(90,150,90),blur=0.35,fluff=(0.6,0.2)),
 'mau_sil': dict(base=(175,178,182),spots=(45,45,50),eyes=(80,140,80),blur=0.35,fluff=(0.6,0.2),forehead_M=(45,45,50)),
 'mau_brz': dict(base=(165,112,60),spots=(55,38,26),eyes=(80,140,80),blur=0.35,fluff=(0.6,0.2),forehead_M=(55,38,26)),
 'pom': dict(base=(228,150,72),headr=8,blur=1.1,fluff=(1.2,1.3),muzzle=(215,140,68),eyes=(45,40,40)),
 'shiba': dict(base=(198,110,52),cheeks=(246,241,235),muzzle=(246,241,235),chest=(246,241,235),belly=(246,241,235),eyes=(50,45,42),blur=0.4,fluff=(0.7,0.3)),
 'wheaten': dict(base=WHEAT,ear_type='floppy',blur=0.8,fluff=(0.9,1.2),eyes=(70,60,55)),
 'leo': dict(base=(192,120,55),ear_type='floppy',maskcol=(42,36,30),muzzle=(42,36,30),ears=(60,45,35),blur=1.0,fluff=(1.1,1.1),eyes=(60,50,45)),
 'staffy': dict(base=(185,140,88),brindle=(60,50,40),chest=(247,247,247),ear_type='floppy',muzzle=(160,120,75),blur=0.35,fluff=(0.5,0.2),eyes=(50,45,42)),
 'gsp': dict(base=(246,246,246),ears=(112,60,42),maskcol=(112,60,42),ticking=(112,60,42),blur=0.35,fluff=(0.7,0.3),eyes=(60,55,50)),
 'gsp2': dict(base=(240,238,235),ears=(105,58,40),maskcol=(105,58,40),ticking=(105,58,40),blur=0.4,fluff=(0.8,0.4),eyes=(60,55,50),chest=(250,250,250)),
 'blackcat': dict(base=(38,36,36),eyes=(100,150,100),blur=0.4,fluff=(0.6,0.3)),
 'tabby': dict(base=(215,150,80),brindle=(90,60,35),eyes=(110,120,90),blur=0.4,fluff=(0.6,0.3)),
}
order=['siamese','birman','ragdoll','bsh','rblue','mau_sil','mau_brz','pom','shiba','wheaten','leo','staffy','gsp','gsp2','blackcat','tabby']
probes=[]
for i,k in enumerate(order):
    rng=np.random.default_rng(100+i)
    img=make_animal(rng,SPECS[k])
    probes.append(img)
X=np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in probes])
np.save('/work/probe3.npy',X.astype(np.float64))
print(X.shape, np.abs(X).max())
print(list(enumerate(order)))
