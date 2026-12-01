# WHY: 16 factorial cat/dog probes, all with the same gray background, varying shape
# (cat/dog), color (golden/ruddy/red/brown), and pattern (rosettes/ticked/stripes/
# sesame/urajiro/solid). This separates "Bengal=rosettes" from "Shiba=urajiro" and
# identifies the Aby (ticked) and MC (striped fluffy) units among u0,u1,u6,u9.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter

def animal(kind, color, pattern, seed, fluff=0.5, urajiro=False, mane=False):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    bg=np.array([150,140,125],float)
    img=np.ones((64,64,3))*bg+gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    if kind=='cat':
        cx,cy,rx,ry=32,40,11,15; hx,hy,hr=32,15,7.5
        earh=2.4  # big pointy ears
    else:
        cx,cy,rx,ry=32,41,15,18; hx,hy,hr=32,16,9
        earh=1.3
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head=((xx-hx)**2+(yy-hy)**2)<=hr**2
    ear=np.zeros((64,64),bool)
    for s in(-1,1):
        ex=hx+s*hr*0.62
        ear|=(np.abs(xx-ex)<=0.5*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-earh*hr)
    if mane:
        mane_m=(((xx-hx)/(hr*1.7))**2+((yy-hy)/(hr*1.7))**2)<=1
    else:
        mane_m=np.zeros((64,64),bool)
    mask=body|head|ear|mane_m
    col=np.ones((64,64,3))*np.array(color,float)
    # fur texture: vertical streaks + noise
    col*= (1+0.08*rng.normal(0,1,(64,64)))[:,:,None]
    col+=gaussian_filter(rng.normal(0,1,(64,64)),0.8)[:,:,None]*10
    if pattern=='rosettes':
        for _ in range(11):
            ur=rng.uniform(-0.85,0.85); vr=rng.uniform(-0.85,0.35)
            px=cx+ur*rx; py=cy+vr*ry; r=rng.uniform(2,3.8)
            col[(np.abs(xx-px)<r)&(np.abs(yy-py)<r*0.72)&mask]*=0.42
        for _ in range(3):  # face spots
            px=hx+rng.uniform(-0.6,0.6)*hr; py=hy+rng.uniform(0,0.6)*hr
            col[((xx-px)**2+(yy-py)**2)<=4)&head]*=0.45
    elif pattern=='ticked':
        col*=(0.72+0.28*(0.5+0.5*np.sin(yy*2.4+0.7)))[:,:,None]
    elif pattern=='stripes':
        d=(np.sin((xx-cx)*0.8)>0.2)&mask
        col[d]*=0.5
        col[(np.sin((xx-hx)*1.3+0.5)>0.2)&head]*=0.5
    elif pattern=='sesame':
        sp2=rng.random((64,64))<0.22
        col[sp2&mask]*=0.3
    if urajiro:
        col[mask&(yy>cy-ry*0.05)]=np.array([248,244,235],float)
        col[head&(yy>hy+hr*0.25)]=np.array([248,244,235],float)
    col+=rng.normal(0,2,(64,64,3))
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.5+0.35*fluff)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

specs=[
 ("cat_golden_rosettes", animal('cat',[200,158,98],'rosettes',9001)),
 ("cat_golden_solid",    animal('cat',[200,158,98],'none',9002)),
 ("cat_ruddy_ticked",    animal('cat',[172,108,62],'ticked',9003)),
 ("cat_ruddy_solid",     animal('cat',[172,108,62],'none',9004)),
 ("cat_brown_stripes_fluffy", animal('cat',[150,110,70],'stripes',9005,fluff=1.2,mane=True)),
 ("cat_brown_solid_fluffy",   animal('cat',[150,110,70],'none',9006,fluff=1.2,mane=True)),
 ("cat_red_urajiro",    animal('cat',[215,125,60],'none',9007,urajiro=True)),
 ("cat_golden_sesame",  animal('cat',[200,158,98],'sesame',9008)),
 ("dog_red_urajiro",    animal('dog',[215,125,60],'none',9009,urajiro=True)),
 ("dog_red_solid",      animal('dog',[215,125,60],'none',9010)),
 ("dog_red_sesame",     animal('dog',[215,125,60],'sesame',9011)),
 ("dog_golden_rosettes",animal('dog',[200,158,98],'rosettes',9012)),
 ("dog_golden_solid",   animal('dog',[200,158,98],'none',9013)),
 ("cat_ruddy_stripes",  animal('cat',[172,108,62],'stripes',9014)),
 ("cat_fawn_solid",     animal('cat',[195,165,125],'none',9015)),
 ("dog_brown_solid",    animal('dog',[120,80,50],'none',9016)),
]
X=np.stack([s[1].transpose(2,0,1).reshape(-1)/63.75-2. for s in specs]).astype(np.float64)
np.save('/work/probe5.npy',X)
json.dump([s[0] for s in specs],open('/work/probe5_names.json','w'))
print(os.path.exists('/work/probe5.npy'),X.shape)
