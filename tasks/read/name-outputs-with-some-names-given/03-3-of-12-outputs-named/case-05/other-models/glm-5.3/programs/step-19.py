# WHY: 16 probes varying Samoyed-like features (pointy ears, curled tail, smile,
# biscuit) vs Great-Pyrenees-like features (floppy ears, gray/tan head patch,
# hanging tail, big frame, smooth coat). Whichever of u2/u3 tracks which feature
# set identifies it.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter

def dog(sp, seed):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    bg=np.array([135,150,125],float)
    img=np.ones((64,64,3))*bg+gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    big=sp.get('big',False)
    if big: cx,cy,rx,ry=32,38,21,24; hx,hy,hr=32,15,12
    else:   cx,cy,rx,ry=32,41,15,18; hx,hy,hr=32,16,9
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head=((xx-hx)**2+(yy-hy)**2)<=hr**2
    fluff=sp.get('fluff',1.1); ears=sp['ears']
    patch=sp.get('patch','none'); tail=sp.get('tail','none')
    smile=sp.get('smile',False); coat=np.array(sp.get('coat',[250,250,250]),float)
    ear=np.zeros((64,64),bool)
    if ears=='pointy':
        for s in(-1,1):
            ex=hx+s*hr*0.62
            ear|=(np.abs(xx-ex)<=0.5*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-1.3*hr)
    else:
        for s in(-1,1):
            exx=hx+s*hr*1.02; eyy=hy+hr*0.45
            ear|=(((xx-exx)/(0.40*hr))**2+((yy-eyy)/(1.05*hr))**2)<=1
    tm=np.zeros((64,64),bool)
    if tail=='curl':
        tcx,tcy,tr=cx+rx*0.75,cy-ry*0.35,6.5
        d=np.sqrt((xx-tcx)**2+(yy-tcy)**2)
        tm|=(d>=tr-2.2)&(d<=tr)&(yy<=tcy+1)
    elif tail=='hang':
        tcx,tcy=cx+rx*0.9,cy+ry*0.55
        tm|=(((xx-tcx)/3.5)**2+((yy-tcy)/9.0)**2)<=1
    mask=body|head|ear|tm
    col=np.ones((64,64,3))*coat
    if fluff>0:
        col+=gaussian_filter(rng.normal(0,1,(64,64)),2.0+1.2*fluff)[:,:,None]*15*min(fluff,1.6)
    col+=rng.normal(0,2.2,(64,64,3))
    if patch!='none':
        pc=np.array([140,140,148] if patch=='gray' else [176,132,86],float)
        col[ear&(xx<hx)]=pc
        col[((xx-(hx-hr*0.45))**2+(yy-(hy-1))**2)<=(0.55*hr)**2]=pc
    eye=np.zeros((64,64),bool)
    for s in(-1,1):
        eye|=((xx-(hx+s*hr*0.42))**2+(yy-(hy+hr*0.05))**2)<=(0.13*hr)**2
    nose=((xx-hx)**2+(yy-(hy+hr*0.5))**2)<=(0.16*hr)**2
    mouth=np.zeros((64,64),bool)
    if smile:
        my=hy+hr*0.55; mr=0.42*hr
        d=np.sqrt((xx-hx)**2+(yy-my)**2)
        mouth|=(np.abs(d-mr)<=0.9)&(yy>=my+mr*0.25)&(np.abs(xx-hx)<=mr)
    else:
        mouth|=(np.abs(xx-hx)<=0.8)&(yy>=hy+hr*0.55)&(yy<=hy+hr*0.85)
    col[eye|nose|mouth]=np.array([35,28,26],float)
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.5+0.4*fluff)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

specs=[
 ("samo_proto",dict(ears='pointy',patch='none',tail='curl',smile=True,big=False,fluff=1.4)),
 ("pyr_proto", dict(ears='floppy',patch='gray',tail='hang',smile=False,big=True,fluff=1.0)),
 ("samo_nosmile",dict(ears='pointy',patch='none',tail='curl',smile=False,big=False,fluff=1.4)),
 ("samo_nocurl",dict(ears='pointy',patch='none',tail='none',smile=True,big=False,fluff=1.4)),
 ("samo_big",  dict(ears='pointy',patch='none',tail='curl',smile=True,big=True,fluff=1.4)),
 ("samo_biscuit",dict(ears='pointy',patch='none',tail='curl',smile=True,big=False,coat=[236,222,196],fluff=1.4)),
 ("pyr_nopatch",dict(ears='floppy',patch='none',tail='hang',smile=False,big=True,fluff=1.0)),
 ("pyr_med",   dict(ears='floppy',patch='gray',tail='hang',smile=False,big=False,fluff=1.0)),
 ("pyr_smile", dict(ears='floppy',patch='gray',tail='hang',smile=True,big=True,fluff=1.0)),
 ("pyr_pointy",dict(ears='pointy',patch='gray',tail='hang',smile=False,big=True,fluff=1.0)),
 ("samo_floppy",dict(ears='floppy',patch='none',tail='curl',smile=True,big=False,fluff=1.4)),
 ("samo_graypatch",dict(ears='pointy',patch='gray',tail='curl',smile=True,big=False,fluff=1.4)),
 ("pyr_tanpatch",dict(ears='floppy',patch='tan',tail='hang',smile=False,big=True,fluff=1.0)),
 ("samo_hangtail",dict(ears='pointy',patch='none',tail='hang',smile=True,big=False,fluff=1.4)),
 ("pyr_smooth",dict(ears='floppy',patch='gray',tail='hang',smile=False,big=True,fluff=0.4)),
 ("samo_plush",dict(ears='pointy',patch='none',tail='curl',smile=True,big=False,fluff=1.9)),
]
X=np.stack([dog(s[1],7000+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,s in enumerate(specs)]).astype(np.float64)
np.save('/work/probe4.npy',X)
json.dump([s[0] for s in specs],open('/work/probe4_names.json','w'))
print(os.path.exists('/work/probe4.npy'),X.shape)
