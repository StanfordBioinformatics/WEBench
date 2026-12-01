# WHY: Build a richer parametric cartoon-animal generator (body/head shapes, ear types, tails,
# coat fluff at two scales, breed-typical markings: urajiro, gloves, spots, M-mark, brindle,
# ticking, mask, mane, beard, eye colours) and save three probe batteries:
# CATS: distinguish BSH vs Russian Blue vs Egyptian Mau for units u9,u10,u11.
import numpy as np
from scipy.ndimage import gaussian_filter

H=W=64
def em(cy,cx,ry,rx):
    hh,ww=np.mgrid[0:H,0:W]; return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def tri(p1,p2,p3):
    hh,ww=np.mgrid[0:H,0:W]; P=np.stack([hh.ravel(),ww.ravel()],1).astype(float)
    p1,p2,p3=map(lambda p:np.array(p,float),(p1,p2,p3))
    v0,v1,v2=p3-p1,p2-p1,P-p1
    d00=v0@v0;d01=v0@v1;d11=v1@v1;den=d00*d11-d01*d01
    u=(d11*(v2@v0)-d01*(v2@v1))/den; v=(d00*(v2@v1)-d01*(v2@v0))/den
    return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def make(rng, s):
    bgc=np.array(s.get('bg',(210,205,200)),float)
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    img=np.stack([np.full((H,W),bgc[c])+nb*6 for c in range(3)],2)
    brx=11.5*s.get('slim',1.0); bry=13.0*s.get('chonk',1.0)
    body=em(42,32,bry,brx)
    hr=s.get('headr',9.5); hrx=s.get('headrx',hr)
    head=em(23,32,hr,hrx)
    hh,ww=np.mgrid[0:H,0:W]
    leg=(hh>=52)&(hh<=62)&(np.abs(ww-27)<=2.6)|((hh>=52)&(hh<=62)&(np.abs(ww-37)<=2.6))
    et=s.get('ear','point'); es=s.get('ear_scale',1.0)
    if et=='point':
        cyy=23-hr*0.55
        ear=tri((cyy-6*es,24),(cyy-6*es,40),(cyy+6*es,32))
        ear|=tri((cyy-6*es,20),(cyy-6*es,32),(cyy+6*es,26))
        ear|=tri((cyy-6*es,32),(cyy-6*es,44),(cyy+6*es,38))
    else:
        ear=em(23-hr*0.6,22,5.5*es,3.0*es)|em(23-hr*0.6,42,5.5*es,3.0*es)
    tt=s.get('tail','curl')
    if tt=='curl':
        tail=em(33,14,6.5,4.0)&~em(33,14,3.5,1.6)
    elif tt=='straight':
        tail=(np.abs(hh-42)<=2.0)&(ww<=20)
    elif tt=='pompom':
        tail=em(22,18,5,5)
    else:
        tail=np.zeros((H,W),bool)
    an=body|head|leg|ear|tail
    base=np.array(s['base'],float); f=s.get('fluff',(0.8,0.6))
    n1=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n1/=n1.std()
    n2=gaussian_filter(rng.normal(0,1,(H,W)),3.0); n2/=n2.std()
    coat=np.tile(base,(H,W,1))+(n1*13*f[0]+n2*10*f[1])[:,:,None]
    for c in range(3): img[:,:,c]=np.where(an,coat[:,:,c],img[:,:,c])
    def paint(m,col): img[m&an]=np.array(col,float)
    if 'ears' in s: paint(ear,s['ears'])
    if 'mask' in s: paint(em(23,32,hr*0.72,hrx*0.8)&head,s['mask'])
    if 'muzzle' in s: paint(em(26,32,hr*0.5,hrx*0.62)&head,s['muzzle'])
    if 'chest' in s: paint(em(46,32,bry*0.75,brx*0.6)&body,s['chest'])
    if 'belly' in s: paint(em(50,32,bry*0.6,brx*0.9)&body,s['belly'])
    if 'cheeks' in s: paint(em(21,26,hr*0.45,hr*0.5)&head,s['cheeks']); paint(em(21,38,hr*0.45,hr*0.5)&head,s['cheeks'])
    if 'urajiro' in s: paint(ear|(em(26,32,hr*0.55,hrx*0.6)&head)|em(48,32,bry*0.8,brx*1.0)&body,s['urajiro'])
    if 'gloves' in s: paint((hh>=58)&(np.abs(ww-27)<=2.8)&leg|(hh>=58)&(np.abs(ww-37)<=2.8)&leg,s['gloves'])
    if 'spots' in s:
        for _ in range(s.get('nspot',16)):
            cy=rng.integers(30,52); cx=rng.integers(22,43); r=rng.uniform(1.4,3.0)
            paint(em(cy,cx,r,r*1.25)&(body|head|leg),s['spots'])
    if 'brindle' in s:
        st=((ww-22-6*np.sin(hh/6.5))%9)<3.0
        paint(st&(body|head|leg),s['brindle'])
    if 'ticking' in s:
        tn=gaussian_filter(rng.normal(0,1,(H,W)),0.55); tn/=tn.std()
        paint((tn>0.62)&(body|head|leg),s['ticking'])
        paint(em(36,22,7,8)&body,s['ticking'])
    if 'M' in s:
        paint((np.abs(ww-32)<1.2)&(hh>=14)&(hh<=19)&head|(np.abs(ww-27)<1.2)&(hh>=17)&(hh<=21)&head|(np.abs(ww-37)<1.2)&(hh>=17)&(hh<=21)&head,s['M'])
    if 'mane' in s: paint(em(32,32,13,14)&~head&body|em(30,32,12,13)&head,s['mane'])
    if 'beard' in s: paint(em(28,32,hr*0.55,hrx*0.55)&head,s['beard'])
    ey=np.array(s.get('eyes',(60,60,60)),float)
    img[em(21,27,1.8,1.8)&head]=ey; img[em(21,37,1.8,1.8)&head]=ey
    img[em(26,32,1.3,1.3)&head]=(45,38,38)
    img=gaussian_filter(img,s.get('blur',0.55))
    return np.clip(img,0,255)

CGRY=(150,155,162); DGRY=(112,120,132); SLV=(178,182,188)
CATS={
 'bsh_a':dict(base=CGRY,headr=11,headrx=10.5,chonk=1.12,ear='point',ear_scale=0.9,fluff=(1.2,0.6),eyes=(205,120,40),blur=0.6,tail='straight'),
 'bsh_b':dict(base=(160,166,174),headr=11.5,headrx=11,chonk=1.18,ear='point',ear_scale=0.85,fluff=(1.1,0.7),eyes=(200,110,35),blur=0.7,tail='straight'),
 'bsh_c':dict(base=CGRY,headr=11,headrx=10.5,chonk=1.1,ear='point',fluff=(1.2,0.6),eyes=(90,140,80),blur=0.6,tail='straight'),
 'bsh_d':dict(base=(172,178,186),headr=12,headrx=11.5,chonk=1.2,ear='point',ear_scale=0.8,fluff=(1.3,0.8),eyes=(210,125,45),blur=0.7,tail='straight'),
 'rblue_a':dict(base=DGRY,headr=9.0,headrx=7.6,slim=0.88,ear='point',ear_scale=1.15,fluff=(0.5,0.15),eyes=(95,155,95),blur=0.4,tail='straight'),
 'rblue_b':dict(base=(120,128,140),headr=8.8,headrx=7.4,slim=0.85,ear='point',ear_scale=1.2,fluff=(0.45,0.12),eyes=(100,160,100),blur=0.35,tail='straight'),
 'rblue_c':dict(base=DGRY,headr=9.0,headrx=7.6,slim=0.88,ear='point',ear_scale=1.15,fluff=(0.5,0.15),eyes=(200,115,40),blur=0.4,tail='straight'),
 'rblue_d':dict(base=(105,112,124),headr=9.2,headrx=7.8,slim=0.9,ear='point',ear_scale=1.1,fluff=(0.9,0.5),eyes=(95,155,95),blur=0.55,tail='straight'),
 'mau_sil_a':dict(base=SLV,headr=9.5,headrx=8.6,slim=0.95,ear='point',ear_scale=1.25,fluff=(0.5,0.15),eyes=(120,170,90),spots=(45,48,52),M=(45,48,52),blur=0.4,tail='straight',nspot=18),
 'mau_sil_b':dict(base=(188,192,198),headr=9.3,headrx=8.4,slim=0.93,ear='point',ear_scale=1.2,fluff=(0.45,0.1),eyes=(115,165,85),spots=(40,42,46),M=(40,42,46),blur=0.4,tail='straight',nspot=20),
 'mau_sil_c':dict(base=SLV,headr=9.5,headrx=8.6,slim=0.95,ear='point',ear_scale=1.25,fluff=(0.5,0.15),eyes=(205,120,40),spots=(45,48,52),M=(45,48,52),blur=0.4,tail='straight',nspot=18),
 'mau_brz_a':dict(base=(178,120,62),headr=9.5,headrx=8.6,slim=0.95,ear='point',ear_scale=1.25,fluff=(0.5,0.15),eyes=(120,170,90),spots=(70,45,25),M=(70,45,25),blur=0.4,tail='straight',nspot=18),
 'ctrl_greytab':dict(base=(168,164,158),headr=10,headrx=9,ear='point',fluff=(0.7,0.3),eyes=(90,140,80),brindle=(70,66,60),blur=0.4,tail='straight'),
 'ctrl_solidgrey_plush':dict(base=CGRY,headr=10.5,headrx=10,chonk=1.05,ear='point',fluff=(1.2,0.6),eyes=(90,140,80),blur=0.6,tail='straight'),
 'ctrl_solidgrey_smooth':dict(base=CGRY,headr=9.5,headrx=8.2,slim=0.9,ear='point',fluff=(0.35,0.1),eyes=(95,155,95),blur=0.3,tail='straight'),
 'ctrl_whitecat':dict(base=(248,246,242),headr=10,headrx=9.2,ear='point',fluff=(0.9,0.5),eyes=(95,155,95),blur=0.5,tail='straight'),
}
order=list(CATS)
X=[]
for i,k in enumerate(order):
    rng=np.random.default_rng(200+i)
    X.append(make(rng,CATS[k]))
X=np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
np.save('/work/probe_cats.npy',X.astype(np.float64))
print(list(enumerate(order))); print(X.shape)
