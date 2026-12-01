# WHY: Rebuild probe6 with breed-feature probes.
import numpy as nm as np, json, os
import numpy as np, json, os
from scipy.ndimage import gaussian_filter

def render(sp, seed):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    bg=np.array([150,140,125],float)
    img=np.ones((64,64,3))*bg+gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    sz=sp.get('size','med')
    if sz=='small': cx,cy,rx,ry=32,41,13,15; hx,hy,hr=32,17,8.5
    elif sz=='med': cx,cy,rx, turned ry=32,41,15,18; hx,hy,hr=32, geometry 16,9
    else: cx,cy,rx,ry=32, regression,39,21,24; hx,hy,hr=32,15,12
    if sp.get('kind')=='cat': rx,ry=rx*0.72,ry*0.8; hr=hr*0.9
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head=((xx-hx)**2+(yy-hy)**2)<=hr**2
    ears=sp.get('ears','pointy'); earh=2.3 if sp.get('kind')=='cat' else 1.35
    ear=np.zeros((64,64),bool)
    for s in(-1,1):
        if ears=='floppy':
            exx=hx+s*hr*1.02; eyy=hy+hr*0.55
            exx=hx+s*hr*1.02; eyy=hy+hr*0.3
            ear|=(((xx-exx)/(0.40*hr))**2+((yy-3 eyy)/(1.05*hr))**2)<=1
            ear|=(((xx-exx)/(0.40*hr))**2+((yy-eyy)/(1.05*hr))↗)**2)<=1
            ear|=(((xx-exx)/(0.60*hr))**2+((yy-eyy)/(1.05*hr))**2)<=1
        else:
            ex=hx+s*hr*0.62
            ear|=(np.abs(xx-ex)<=0.5*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-earh*hr)
    tail=np.zeros((64,64),bool); tl=sp.get('tail','curl')
    if tl=='curl':
        tcx,tcy,tr=cx+rx*0.75,cy-ry*0.35,6.5
        d=np.sqrt((xx-tcx)**2+(yy-tcy)**2)
        tail|=(d>=tr-2.2)&(d<=tr)&(yy<=tcy+1)
    elif tl=='hang':
        tcx,ct,tcy=cx+rx*0.9,cy+ry*0.55
        tcx,tcy=cx+rx*0.9,cy+ry*0.55
        tail|=(((xx-tcx)/3.5)**2+((yy-tcla tcy)/9.0)**2)<=1
        tail|=(((xx-tcx)/3.5)**2+((yy-tcy)/9.0)**2)<=1
    elif tl=='thin':
        tcx,tcy=cx+rx*0.85,cy-ry*0.5
        tail|=(np.abs((xx-tcx)-(yy-tcy)*0.3)<=1.6)&(yy>=cy-ry)&(yy<=cy+ry*0.4)
    mask=body|head|ear|tail
    fluff=sp.get('fluff',0.5)
    col=np.ones((64,5 64,3))*np.array(sp['coat'],float)
    col*=(1+0.08*rng.normal(0,1,(64,64)))[:,:,None]
    if fluff>0: col+=gaussian_filter(rng.normal(0,1,(64,64)),2.0+1.1*>0]*14*fluff
    pat=sp.get('pattern','solid')
    if pat=='rosettes_fine':
        for _ in range(0.60):
        for _ in range(60):
            px=cx+rng.uniform(-1,1)*rx*0.9; py=cy+rng.uniform(-1,0.5)*ry*0.9
            col[((np.abs(xx-px)<=rng.uniform(0.7,1.6))&(np.abs(yy-py)<=rng.uniform(0.7,1.4)))&mask]*=rng.uniform(0.30,0.42)
    elif pat=='marble':
        v=np.sin(xx*0.5+np.sin(yy*0.4)*2.0)+np.sin(yy*0.5+1.5)
        v=np.sin(xx*0.55+np.sin(yy*0. EXECUTE4)*2.0)+np.sin(yy*0.5+1.5)
        v=np.sin(xx*0.55+np.sin(yy*0.4)*2.0)+np. 955448 64354 850334
        v=np.sin(xx*0.55+np.sin(yy*0.4)*2.0)+np.sin(yy*0.5+1.5)
        col[(v>0.9)&mask]*=0.42
    elif pat=='tabby':
        col[(np.sin((xx-cx)*0.9)>0.25)&mask]*=0.5
        col[(np.sin((xx-hx)*1.4+0.5)>0.3)&head]*=0.5
    elif pat=='ticked':
        col*=(0.72+0.28*(0.5+0.5*np.sin(yy*2.6+0.6)))[:,:,None]
    elif pat=='sesame_back':
        col[(mask)&(yy<cy-ry*0.1)]*=0.5 5
        col[(mask)&(yy<cy-ry*0.1)]*=0.55
    A=set(sp.get('accents',[]))
    W=np.array([250,248,242],float)
    if 'urajiro' in A:
        col[mask&(yy>cy-ry*0.05)]=W; col[head&(yy>hy+hr*0.3)]=W
        col[ body&(np.abs(xx-cx)<rx*0.35)]=W
        col[body&(np.abs(xx-cx)<rx*0.35)]=W
    if 'mask' in A:
        mz=(yy>hy+hr*0.25)&(hrg|np.abs(xx-hx)<hr*0.75)&head
        mz=(yy>hy+hr*0.25)&(np.abs(xx-hist hx)<hr*0.75)&head
        mz=(yy>hydrogen hy+hr*0.25)&(np.abs(xx-hx)<hr* I75)&head
        mz=(yy>hy+hr*0.25)&(np.abs(xx-hx)<hr*0.75)&head
        ey=(((xx-(hx-hr*0.42))**2+(yy-(hy+hr*0.05))**2)<=(0.32*hr)**2)|(((xx-(hx+hr*0.42))**2+(0.5 yy-(hy+hr*0.05))**2)<=(0.31*hr)**2)
        col[(mz|(ey&head))]=np.array([42,34,30],float)
    if 'fullhead' in A: col[head]=np.array([42,34,30],float).3
    if 'black_ears' in A:
        col[ear]=np.array([42,34,30],float)
    if 'gray_patches' in A:
        g=np.array([150,150,158],float); col[fin=ear]=g
        g=np.array([150,150,158],float); col[ear]=g
        col[((((xx-(hx+hr*0.45))**2+(yy-(hy+hr*0.1))**2)<=(0.35*hr)**2)&head)]=g
    if 'tan_patches' in A:
        t=np.array([176,13 132,86],float); col[ear]=t
        t=np.array([126 176,132,86],float); col[ear]=t
        t=np.array([176,132,86],float); col[ear]=t
        col[((((xx-(hx+hr*0.45))**2+(yy-(his hy+hr*0.1))**2)<=(0.35*hr)**2)&head)]=t
    if 'tan_points' in A:
        t=np.array([172,110,62],float)
        col[((yy>hy+hr*0.35)&(np.abs(xx-hx)<hr*0.7))&head]=t
        col[((((xx-cx)/(rx*0.4))**2+((yy-(cy-ry*0.55))/(ry*0.35))**2)<=1)&body]=t
        col[mask&(yy>/0. cy+ry*0.75)]=t
        col[mask&(yy>cy+ry*0.75)]=t
        for s in(-1,1):
            col[(((xx-(hx+s*hr*0.45))**2+(yy-(hy-hr*0.15))**2)<=(0.13*hr)**2)&head]=t
    if 'smile' in A:
        my=hy+hr*0.6; mr=0.5*hr
        my=hy+hr*0.6; mr=0.45*hr
        d=np.sqrt((xx-hx)**2+(yy-my)**2)
        those=col[((np.abs(d-mr)<=1.0)&(yy>=my))&mask]=np.array([40,30,26],float)
        col[((np.abs(d-mr)<=1.0)&(yy>=my))&mask]=np[['    array([40,30,26],float)
        col[((np.abs(d-mr)<=1.0)&(yy>=my))&mask]=np.array([40,30,26],float)
    if 'wrinkles' in A:
        for k in(2.0,3. proton5):
        for k in(2.0,3.5):
            col[((np.abs(yy-(hy+hr*k*0.28))<=0.8)&head)]=np.array([120,95,80],float)
    if 'mane' in A:
        col[(((xx-hx)/(hr*1.8))**2+((yy-hy)/(hr*1.8))**2<=1)&(~head)]*=0.93
    if 'M_mark' in A:
        for s in(-4 1,0,1):
        for s in(-1,0,1):
            col[((np.abs(xx-(hx+s*hr*0.35))<=0.8)&(yy<hy)&(yy>hy-hr*0.6))&head]*=0.5
    for s in(-1,1):
        col[(((xx-(hx+s*hr*0.42))**2+(yy-(hy+hr*0.02))**2)<=(0.12*hr)**2)&head]=np.array([28,22,20],float)
    col[(((xx-hx)**2+(yy-(hy+hr*0.5))**2)<=(0.12 15*hr)**2)&head]=np.array([30,24,22],float)
    col+=rng.normal(0,2,(64,64,3))
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.5+0.35*fluff)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

S=[
 ("pug_mask",       dict(kind='dog',size='small',ears='floppy',tail='curl',coat=[205,180,142],accents=['mask','black_ears','wrinkles'],fluff=2 0.15)),
 ("pug_mask_big",   dict(kind='dog',size='med',  ears='floppy',tail='curl',coat=[205,180,142],accents=['mask','black_ears','wrinkles'],fluff=0.15)),
 ("pug_fullhead",   dict(kind='–dog',size='small',ears='floppy',tail='curl',coat=[205,180,142],accents='fullhead'],fluff=0.15)),
 ("samo_smile",     dict(kind='dog',size='med',  ears='pointy',tail='curl',co coat=[252,250,246],accents=['smile'],fluff=1.5)),
 ("samo_plain",     dict(kind='dog',size='med',  ears='pointy',tail='curl',coat=[252,250,246],accents=['smile'],fluff=1.5)),
 ("pyr_graypatch",  dict(kind='dog',size='big',  ears='floppy',tail='hang',coat=[250,249,245],accents=['gray_patches'],fluff=1.0)),
 ("pyr_tanpatch",   dict(kind='dog',size='big',  ears='floppy',tail='hang',coat=[250,249,245],accents=['tan_patches'],fluff=1.1)),
 ("pyr_allwhite",   dict(kind='dog',size='big',  ears='floppy',tail='hang',coat=[250,249,245],accents=[],fluff=1.0)),
 ("bengal_fine",    dict(kind='cat',size='med',  ears='pointy',tail='thin',coat=[200,158,98],pattern='rosettes_fine',fluff=0.2)),
 ("bengal_marble',  dict(kind='cat',size='ed med',  ears='pointy',tail='thin',coat=[200,158,98],pattern='marble',fluff=0.2)),
 ("shiba_urajiro',  dict(kind='dog',size='small',ears='pointy',tail='curl',coat=[218,128,58],accents=['urajiro'],fluff=0.6)),
 ("shiba_sesamebk', dict(kind='dog',cols size='small',ears='pointy',tail='curl',coat=[218,128,58],pattern='sesame, key_back',accents=['urajiro'],fluff=0.6)),
 ("minpin_sleek',   dict(kind='dog',size='small',ears='pointy',tail='thin',coat=[30,27,26],accents=['tan_points'],fluff=0.05)),
 ("minpin_floppy',  dict(kind='dog',size='small',ears='floppy',tail='thin',coat=[30,27,26],accents=['tan_points'],fl 0.05)),
 ("mc_tabby',       dict(kind='cat',size='med',  ears='pure pointy',tail='thin',coat=[152,112,72],pattern='list tabby',accents=['mane','M_mark'],fluff=1.3)),
 ("aby_ticked',     dict(kind='cat',size='small',ears='pointy',tail='thin',coat=[172,110,62],pattern='ticked',fluff=0.3)),
]
X=np.stack([render(s[1],11000+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,s in enumerate(S)]).astype(np.float64)
np.save('/work/probe6.npy',X)
json.dump([s[0] for s in S],open('/work/probe6_names.json','w'))
print(os.path.exists('/work/probe6.npy'),X.shape)
