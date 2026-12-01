# WHY: Decisive probes with uniform gray background: shiba signatures (red + curl tail
# + urajiro + pointy ears; sesame back), bengal signatures (marble vs rosette, cat and
# dog), MC soft tabby, plus sanity probes for the assigned units.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter

def R(sp, seed):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    bg=np.array([150,140,125],float)
    img=np.ones((64,64,3))*bg+gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    sz=sp.get('size','med'); kind=sp.get('kind','dog')
    if sz=='small': cx,cy,rx,ry,hx,hy,hr=32,41,13,15,32,17,8.5
    elif sz=='med': cx,cy,rx,ry,hx,hy,hr=32,41,15,18,32,16,9
    else: cx,cy,rx,ry,hx,hy,hr=32,39,21,23,32,15,12
    if kind=='cat': rx,ry,hr=rx*0.72,ry*0.8,hr*0.9
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head=((xx-hx)**2+(yy-hy)**2)<=hr**2
    ear=np.zeros((64,64),bool)
    if sp.get('ears','pointy')=='pointy':
        eh=2.3 if kind=='cat' else 1.35
        for s in(-1,1):
            ex=hx+s*hr*0.62
            ear|=(np.abs(xx-ex)<=0.5*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-eh*hr)
    else:
        for s in(-1,1):
            exx=hx+s*hr*1.02; eyy=hy+hr*0.3
            ear|=(((xx-exx)/(0.55*hr))**2+((yy-eyy)/(1.05*hr))**2)<=1
    tail=np.zeros((64,64),bool); tl=sp.get('tail','none')
    if tl=='curl':
        tcx,tcy,tr=cx+rx*0.75,cy-ry*0.4,6.5
        d=np.sqrt((xx-tcx)**2+(yy-tcy)**2)
        tail|=(d>=tr-2.2)&(d<=tr)&(yy<=tcy+1)
    elif tl=='hang':
        tcx,tcy=cx+rx*0.9,cy+ry*0.5
        tail|=(((xx-tcx)/3.5)**2+((yy-tcy)/9.0)**2)<=1
    elif tl=='thin':
        tcx,tcy=cx+rx*0.85,cy-ry*0.5
        tail|=(np.abs((xx-tcx)-(yy-tcy)*0.3)<=1.6)&(yy>=cy-ry)&(yy<=cy+ry*0.4)
    mask=body|head|ear|tail
    fl=sp.get('fluff',0.4)
    col=np.ones((64,64,3))*np.array(sp['coat'],float)
    col*=(1+0.08*rng.normal(0,1,(64,64)))[:,:,None]
    if fl>0: col+=gaussian_filter(rng.normal(0,1,(64,64)),2.0+1.1*fl)[:,:,None]*14*fl
    p=sp.get('pattern','solid')
    if p=='rosettes':
        for _ in range(12):
            px=cx+rng.uniform(-.9,.9)*rx; py=cy+rng.uniform(-.9,.3)*ry; r=rng.uniform(2,3.5)
            col[((np.abs(xx-px)<r)&(np.abs(yy-py)<r*0.7))&mask]*=0.42
    elif p=='marble':
        v=np.sin(xx*0.5+np.sin(yy*0.45)*2.2)+np.sin(yy*0.55+1.7)+0.3*np.sin(xx*1.3+yy*0.9)
        col[(v>0.9)&mask]*=0.42
    elif p=='sesame':
        col[(rng.random((64,64))<0.25)&mask]*=0.30
    elif p=='sesame_back':
        col[(rng.random((64,64))<0.3)&mask&(yy<cy-ry*0.1)]*=0.35
    elif p=='soft_tabby':
        col*=(1-0.13*(0.5+0.5*np.sin((xx-cx)*0.7)))[:,:,None]
    elif p=='ticked':
        col*=(0.75+0.25*(0.5+0.5*np.sin(yy*2.5+0.6)))[:,:,None]
    A=set(sp.get('accents',[])); W=np.array([250,248,242],float)
    if 'urajiro' in A:
        col[mask&(yy>cy-ry*0.05)]=W; col[head&(yy>hy+hr*0.3)]=W
        col[body&(np.abs(xx-cx)<rx*0.35)]=W
    if 'white_belly' in A: col[mask&(yy>cy+ry*0.15)]=W
    if 'gray_patches' in A:
        g=np.array([155,155,162],float); col[ear]=g
        col[((((xx-(hx+hr*0.4))**2+(yy-(hy+hr*0.15))**2)<=(0.4*hr)**2)&head)]=g
        col[(rng.random((64,64))<0.06)&mask&(yy<cy-ry*0.3)]=g
    if 'tan_points' in A:
        t=np.array([168,105,58],float)
        col[((yy>hy+hr*0.35)&(np.abs(xx-hx)<hr*0.7))&head]=t
        col[mask&(yy>cy+ry*0.7)]=t
        col[((((xx-cx)/(rx*0.4))**2+((yy-(cy-ry*0.55))/(ry*0.35))**2)<=1)&body]=t
    if 'mask' in A:
        col[(yy>hy+hr*0.3)&(np.abs(xx-hx)<hr*0.8)&head]=np.array([45,38,34],float)
        col[ear]=np.array([45,38,34],float)
    if 'beard' in A:
        col[(yy>hy+hr*0.4)&(np.abs(xx-hx)<hr*0.9)&head]*=0.55
    if 'mane' in A:
        col[((((xx-hx)/(hr*1.8))**2+((yy-hy)/(hr*1.8))**2<=1)&(~head))]*=0.93
    for s in(-1,1):
        col[(((xx-(hx+s*hr*0.42))**2+(yy-(hy+hr*0.02))**2)<=(0.12*hr)**2)&head]=np.array([28,22,20],float)
    col[(((xx-hx)**2+(yy-(hy+hr*0.5))**2)<=(0.15*hr)**2)&head]=np.array([30,24,22],float)
    col+=rng.normal(0,2,(64,64,3))
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.5+0.35*fl)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

S=[
 ("shiba_sig",       dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[218,128,58],accents=['urajiro'],fluff=0.5)),
 ("shiba_sig_sesame",dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[210,120,55],pattern='sesame_back',accents=['urajiro'],fluff=0.5)),
 ("bengal_marble_cat",dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[198,155,96],pattern='marble',accents=['white_belly'],fluff=0.1)),
 ("bengal_rosette_cat",dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[198,155,96],pattern='rosettes',accents=['white_belly'],fluff=0.1)),
 ("bengal_marble_dog",dict(kind='dog',size='med',ears='pointy',tail='thin',coat=[198,155,96],pattern='marble',accents=['white_belly'],fluff=0.1)),
 ("flat_red_dog",    dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[218,128,58],fluff=0.4)),
 ("flat_red_cat",    dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[218,128,58],fluff=0.2)),
 ("sesame_red_dog",  dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[210,120,55],pattern='sesame',accents=['urajiro'],fluff=0.4)),
 ("mc_soft_tabby",  dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[160,120,80],pattern='soft_tabby',accents=['mane'],fluff=1.3)),
 ("mc_fluffy_brown", dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[150,115,78],accents=['mane'],fluff=1.3)),
 ("pug_sig",         dict(kind='dog',size='small',ears='floppy',tail='curl',coat=[205,180,142],accents=['mask'],fluff=0.1)),
 ("minpin_sig",      dict(kind='dog',size='small',ears='pointy',tail='thin',coat=[32,28,28],accents=['tan_points'],fluff=0.05)),
 ("scottie_sig",     dict(kind='dog',size='small',ears='pointy',tail='none',coat=[42,36,34],accents=['beard'],fluff=0.15)),
 ("samo_sig",        dict(kind='dog',size='med',ears='pointy',tail='curl',coat=[252,250,246],fluff=1.5)),
 ("pyr_sig",         dict(kind='dog',size='big',ears='floppy',tail='hang',coat=[250,249,245],accents=['gray_patches'],fluff=1.0)),
 ("pom_sig",         dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[235,155,70],fluff=1.4)),
]
X=np.stack([R(s[1],20000+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,s in enumerate(S)]).astype(np.float64)
np.save('/work/probe7.npy',X)
json.dump([s[0] for s in S],open('/work/probe7_names.json','w'))
print(os.path.exists('/work/probe7.npy'),X.shape,[s[0] for s in S])
