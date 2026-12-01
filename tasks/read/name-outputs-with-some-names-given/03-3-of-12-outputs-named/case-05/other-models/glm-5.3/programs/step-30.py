# WHY: Focused u2/u3 (Great Pyrenees vs Samoyed) disambiguation: 12 white-dog probes
# with systematic ablations (size, ears, tail, patches, fluff, smile, tint) plus 4
# re-seeded checks for u1/u6/u5/u9.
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
    if p=='speckle':
        col[(rng.random((64,64))<0.30)&mask]*=0.30
    elif p=='outline_ros':
        for _ in range(14):
            px=cx+rng.uniform(-.9,.9)*rx; py=cy+rng.uniform(-.9,.4)*ry; r=rng.uniform(1.6,3.2)
            d=np.sqrt((xx-px)**2+(yy-py)**2)
            col[((d>=r*0.65)&(d<=r))&mask]*=0.35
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
    if 'tan_patches' in A:
        g=np.array([180,140,90],float); col[ear]=g
        col[((((xx-(hx+hr*0.4))**2+(yy-(hy+hr*0.15))**2)<=(0.4*hr)**2)&head)]=g
    if 'smile' in A:
        my=hy+hr*0.55; mr=0.42*hr
        d=np.sqrt((xx-hx)**2+(yy-my)**2)
        col[((np.abs(d-mr)<=1.0)&(yy>=my))&mask]=np.array([120,70,60],float)
    if 'mask' in A:
        col[(yy>hy+hr*0.3)&(np.abs(xx-hx)<hr*0.8)&head]=np.array([45,38,34],float)
        col[ear]=np.array([45,38,34],float)
    if 'tan_points' in A:
        t=np.array([168,105,58],float)
        col[((yy>hy+hr*0.35)&(np.abs(xx-hx)<hr*0.7))&head]=t
        col[mask&(yy>cy+ry*0.7)]=t
    for s in(-1,1):
        col[(((xx-(hx+s*hr*0.42))**2+(yy-(hy+hr*0.02))**2)<=(0.12*hr)**2)&head]=np.array([28,22,20],float)
    col[(((xx-hx)**2+(yy-(hy+hr*0.5))**2)<=(0.15*hr)**2)&head]=np.array([30,24,22],float)
    col+=rng.normal(0,2,(64,64,3))
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.5+0.35*fl)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

S=[
 ("samo_plush",   dict(size='med',ears='pointy',tail='curl',coat=[252,250,246],fluff=1.9,accents=['smile'])),
 ("samo_smile",   dict(size='med',ears='pointy',tail='curl',coat=[252,250,246],fluff=1.5,accents=['smile'])),
 ("samo_nocurl",  dict(size='med',ears='pointy',tail='none',coat=[252,250,246],fluff=1.5)),
 ("samo_big",     dict(size='big',ears='pointy',tail='curl',coat=[252,250,246],fluff=1.5,accents=['smile'])),
 ("samo_floppy",  dict(size='med',ears='floppy',tail='curl',coat=[252,250,246],fluff=1.5)),
 ("samo_biscuit", dict(size='med',ears='pointy',tail='curl',coat=[240,232,208],fluff=1.5)),
 ("white_flat_sm",dict(size='small',ears='pointy',tail='curl',coat=[252,250,246],fluff=0.2)),
 ("pyr_gray",     dict(size='big',ears='floppy',tail='hang',coat=[251,250,247],accents=['gray_patches'],fluff=1.0)),
 ("pyr_plain",    dict(size='big',ears='floppy',tail='hang',coat=[251,250,247],fluff=1.0)),
 ("pyr_med",      dict(size='med',ears='floppy',tail='hang',coat=[251,250,247],accents=['gray_patches'],fluff=1.0)),
 ("pyr_tan",      dict(size='big',ears='floppy',tail='hang',coat=[251,250,247],accents=['tan_patches'],fluff=1.0)),
 ("pyr_pointy",   dict(size='big',ears='pointy',tail='hang',coat=[251,250,247],accents=['gray_patches'],fluff=1.0)),
 ("shiba_v2",     dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[218,128,58],accents=['urajiro'],fluff=0.5)),
 ("bengal_v2",    dict(kind='cat',size='med',ears='pointy',tail='thin',coat=[198,158,100],pattern='speckle',accents=['white_belly'],fluff=0.1)),
 ("aby_v2",       dict(kind='cat',size='small',ears='pointy',tail='thin',coat=[172,110,62],pattern='ticked',fluff=0.15)),
 ("pug_v2",       dict(kind='dog',size='small',ears='floppy',tail='curl',coat=[205,180,142],accents=['mask'],fluff=0.1)),
]
X=np.stack([R(s[1],41000+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,s in enumerate(S)]).astype(np.float64)
np.save('/work/probe9.npy',X)
json.dump([s[0] for s in S],open('/work/probe9_names.json','w'))
print(os.path.exists('/work/probe9.npy'),X.shape)
