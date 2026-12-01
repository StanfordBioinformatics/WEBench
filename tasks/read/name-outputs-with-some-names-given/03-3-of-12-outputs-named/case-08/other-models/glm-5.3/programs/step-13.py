# WHY: Build an improved parametric animal generator (overall scale, body/head shape, erect vs
# pendant ears, tail types, coat textures smooth/plush/wavy/long, markings incl. urajiro, beard,
# mane, mask, ear-tips, spots, brindle) and generate three feature-ablation probe batteries:
# DOG_B (Pom/Shiba/Wheaten), DOG_C (Leo/Staffy), CAT_A (BSH/Mau/RBlue).
import numpy as np
from scipy.ndimage import gaussian_filter

H=W=64
class Dr:
    def __init__(self, rng, scale=1.0, bg=(214,209,203)):
        self.s=scale; self.rng=rng
        nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
        self.img=np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)
    def em(self,cy,cx,ry,rx):
        s=self.s; hh,ww=np.mgrid[0:H,0:W]
        return (((hh-(32+(cy-32)*s))/(ry*s))**2+((ww-(32+(cx-32)*s))/(rx*s))**2)<=1
    def tri(self,p1,p2,p3):
        s=self.s
        pts=[(32+(p[0]-32)*s,32+(p[1]-32)*s) for p in (p1,p2,p3)]
        hh,ww=np.mgrid[0:H,0:W]; P=np.stack([hh.ravel(),ww.ravel()],1).astype(float)
        p1,p2,p3=map(lambda p:np.array(p,float),pts)
        v0,v1,v2=p3-p1,p2-p1,P-p1
        d00=v0@v0;d01=v0@v1;d11=v1@v1;den=d00*d11-d01*d01
        if den==0: return np.zeros((H,W),bool)
        u=(d11*(v2@v0)-d01*(v2@v1))/den; v=(d00*(v2@v1)-d01*(v2@v0))/den
        return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def coat_delta(rng,kind,fluff):
    n1=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n1/=n1.std()+1e-9
    n2=gaussian_filter(rng.normal(0,1,(H,W)),3.0); n2/=n2.std()+1e-9
    hh,ww=np.mgrid[0:H,0:W]
    if kind=='smooth': d=n1*5+n2*4
    elif kind=='plush': d=n1*17+n2*8
    elif kind=='wavy': d=n1*8+n2*6+9*np.sin(ww/3.2)*np.sin(hh/4.3)
    elif kind=='long':
        st=gaussian_filter(rng.normal(0,1,(H,W)),(2.4,0.55)); st/=st.std()+1e-9
        d=st*15+n1*7+n2*5
    return d*fluff

def make_animal(rng,s):
    dr=Dr(rng,s.get('scale',1.0),s.get('bg',(214,209,203)))
    sc=dr.s
    bry=13.0*s.get('chonk',1.0); brx=11.5*s.get('slim',1.0)
    body=dr.em(42,32,bry,brx)
    hr=s.get('head_r',9.5); hrx=s.get('head_rx',hr); hcy=s.get('head_cy',23)
    head=dr.em(hcy,32,hr,hrx)
    hh,ww=np.mgrid[0:H,0:W]
    lw=s.get('legw',2.6)
    leg=((hh>=52)&(hh<=62)&(np.abs(ww-27)<=lw*sc))|((hh>=52)&(hh<=62)&(np.abs(ww-37)<=lw*sc))
    et=s.get('ear','tri'); es=s.get('ear_scale',1.0)
    if et=='tri':
        cyy=hcy-hr*0.55
        ear=dr.tri((cyy-6*es,24),(cyy-6*es,40),(cyy+6*es,32))
        ear|=dr.tri((cyy-6*es,20),(cyy-6*es,32),(cyy+6*es,26))
        ear|=dr.tri((cyy-6*es,32),(cyy-6*es,44),(cyy+6*es,38))
    else:
        ear=dr.em(hcy+2,22-hr*0.5,6.5*es,3.2*es)|dr.em(hcy+2,42+hr*0.5,6.5*es,3.2*es)
    tt=s.get('tail','curl')
    if tt=='curl': tail=dr.em(33,14,6.5,4.0)&~dr.em(33,14,3.4,1.6)
    elif tt=='plume': tail=dr.em(29,17,7.5,5.5)
    elif tt=='sabre':
        tail=np.zeros((H,W),bool)
        for t in range(12): tail|=dr.em(44-t*0.45,22-t*0.75,2.6,2.6)
    elif tt=='stub': tail=dr.em(43,20,3.5,3.5)
    else: tail=np.zeros((H,W),bool)
    an=body|head|leg|ear|tail
    base=np.array(s['base'],float); fl=s.get('fluff',1.0)
    d=coat_delta(rng,s.get('coat','plush'),fl)
    coat=np.tile(base,(H,W,1))+d[:,:,None]
    for c in range(3): dr.img[:,:,c]=np.where(an,coat[:,:,c],dr.img[:,:,c])
    def paint(m,col): dr.img[m&an]=np.array(col,float)
    if 'ears' in s: paint(ear,s['ears'])
    if 'ear_tips' in s: paint(ear&(hh<hcy-2),s['ear_tips'])
    if 'mask' in s: paint(dr.em(hcy,32,hr*0.72,hrx*0.8)&head,s['mask'])
    if 'muzzle' in s: paint(dr.em(hcy+3,32,hr*0.5,hrx*0.62)&head,s['muzzle'])
    if 'chest' in s: paint(dr.em(46,32,bry*0.75,brx*0.6)&body,s['chest'])
    if 'belly' in s: paint(dr.em(50,32,bry*0.6,brx*0.9)&body,s['belly'])
    if 'cheeks' in s:
        paint(dr.em(hcy-2,26,hr*0.45,hr*0.5)&head,s['cheeks']); paint(dr.em(hcy-2,38,hr*0.45,hr*0.5)&head,s['cheeks'])
    if 'urajiro' in s:
        paint(ear|(dr.em(hcy+3,32,hr*0.55,hrx*0.6)&head)|dr.em(48,32,bry*0.8,brx*1.0)&body,s['urajiro'])
    if 'gloves' in s: paint(leg&(hh>=58),s['gloves'])
    if 'spots' in s:
        for _ in range(s.get('nspot',16)):
            cy=rng.integers(30,52); cx=rng.integers(22,43); r=rng.uniform(1.4,3.0)
            paint(dr.em(cy,cx,r,r*1.25)&(body|head|leg),s['spots'])
    if 'brindle' in s:
        st=((ww-22-6*np.sin(hh/6.5))%9)<3.0
        paint(st&(body|head|leg),s['brindle'])
    if 'ticking' in s:
        tn=gaussian_filter(rng.normal(0,1,(H,W)),0.55); tn/=tn.std()+1e-9
        paint((tn>0.62)&(body|head|leg),s['ticking'])
        paint(dr.em(36,22,7,8)&body,s['ticking'])
    if 'M' in s:
        paint(((np.abs(ww-32)<1.2)&(hh>=14)&(hh<=hcy)&head)|((np.abs(ww-27)<1.2)&(hh>=17)&(hh<=hcy+1)&head)|((np.abs(ww-37)<1.2)&(hh>=17)&(hh<=hcy+1)&head),s['M'])
    if 'mane' in s:
        m=(dr.em(34,32,14,15)&~head)|dr.em(30,32,12,13)&head
        paint(m,s['mane'])
        mm=m&an
        dd=coat_delta(rng,'long',1.2)
        for c in range(3): dr.img[:,:,c]=np.where(mm,np.array(s['mane'],float)+dd[:,:,None][:,:,0]*0.6,dr.img[:,:,c])
    if 'beard' in s:
        bm=dr.em(hcy+4,32,hr*0.62,hrx*0.6)&head
        paint(bm,s['beard'])
    if 'fall' in s:
        fm=(hh>=hcy-4)&(hh<=hcy+1)&head&((np.abs(ww-32)<hr*0.9))
        paint(fm,s['fall'])
    ey=np.array(s.get('eyes',(60,60,60)),float)
    dr.img[dr.em(hcy-2,27,1.8,1.8)&head]=ey; dr.img[dr.em(hcy-2,37,1.8,1.8)&head]=ey
    dr.img[dr.em(hcy+3,32,1.3,1.3)&head]=(45,38,38)
    img=gaussian_filter(dr.img,s.get('blur',0.55))
    return np.clip(img,0,255)

ORANGE=(217,120,45); RED=(172,82,32); WHEAT=(214,183,131); CREAM=(240,228,205)
URAJ=(248,242,232)
DB={'spitz':dict(ear='tri',tail='curl',coat='plush',head_r=8.5,head_cy=23),
    'terrier':dict(ear='flop',tail='sabre',coat='wavy',head_r=9.0,head_cy=23)}
def shp(base,shape,**kw):
    d=dict(DB[shape]); d.update(kw); d['base']=base; return d
B1=[
 shp(ORANGE,'spitz',urajiro=URAJ),                                   #0 shiba-canonical
 shp(ORANGE,'spitz'),                                                #1 no urajiro
 shp(RED,'spitz',urajiro=URAJ),                                      #2 red+urajiro
 shp(WHEAT,'spitz',urajiro=URAJ),                                    #3 wheat+urajiro
 shp(CREAM,'spitz'),                                                 #4 cream spitz
 shp(ORANGE,'spitz',scale=0.65),                                     #5 tiny orange spitz (pom)
 shp(ORANGE,'spitz',scale=0.6,coat='long',fluff=1.2),                 #6 tiny long-fluff (pom)
 shp(WHEAT,'spitz'),                                                 #8 wheat spitz no urajiro
 shp(WHEAT,'terrier',beard=WHEAT,fall=WHEAT),                        #8 wheaten-canonical
 shp(WHEAT,'terrier'),                                               #9 wheat terrier no beard
 shp(ORANGE,'terrier',beard=ORANGE,fall=ORANGE),                     #10 orange+beard
 shp(CREAM,'terrier',beard=CREAM,fall=CREAM),                        #11 cream+beard
 shp(ORANGE,'spitz',urajiro=URAJ,scale=0.65),                        #12 small shiba
 shp(WHEAT,'spitz',urajiro=URAJ,scale=0.65),                         #13 small wheat+urajiro
 shp(WHEAT,'terrier',beard=WHEAT,fall=WHEAT,fluff=1.25,blur=0.8),    #14 strong wavy wheaten
 shp(ORANGE,'spitz',tail='plume',coat='long',scale=0.7,fluff=1.15),  #15 pom plume long
]
LEO_T=(196,124,56); FAWN=(188,140,90); BRIN=(70,58,46)
B2=[
 dict(base=LEO_T,coat='long',ear='flop',tail='sabre',scale=1.35,head_r=9,mask=(52,44,36),ear_tips=(52,44,36),mane=(168,102,45),blur=0.9), #0 leo-canonical
 dict(base=LEO_T,coat='long',ear='flop',tail='sabre',scale=1.35,head_r=9,blur=0.9),       #1 no mask/mane
 dict(base=LEO_T,coat='smooth',ear='flop',tail='sabre',scale=1.35,head_r=9,mask=(52,44,36),blur=0.4),  #2 leo colors sleek
 dict(base=FAWN,coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,chest=(247,247,247),blur=0.35), #3 staffy fawn+white
 dict(base=FAWN,coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,brindle=BRIN,chest=(247,247,247),blur=0.35), #4 staffy brindle
 dict(base=(45,45,45),coat='smooth',ear='flop',tail='stub',head_r=10,head_rx=10,chest=(247,247,247),blur=0.35), #5 staffy black+white
 dict(base=(120,128,140),coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,blur=0.35), #6 staffy blue
 dict(base=FAWN,coat='long',ear='flop',tail='sabre',head_r=10,brindle=BRIN,blur=0.8),   #7 brindle+long (ablation)
 dict(base=(70,55,42),coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,mask=(40,35,30),blur=0.35), #8 dark+mask sleek
 dict(base=LEO_T,coat='long',ear='flop',tail='sabre',scale=1.35,head_r=9,mask=(48,40,32),mane=(160,96,42),blur=0.95), #9 leo seed2
 dict(base=(160,80,40),coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,muzzle=(120,60,32),blur=0.35), #10 red sleek dark muzzle
 dict(base=LEO_T,coat='long',ear='flop',tail='sabre',scale=1.3,head_r=9,mask=(55,47,38),mane=(170,105,48),blur=1.0), #11 leo seed3
 dict(base=(196,124,56),coat='plush',ear='flop',tail='sabre',head_r=9.5,mask=(52,44,36),blur=0.6), #12 plush tan+mask
 dict(base=FAWN,coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,brindle=(60,50,42),blur=0.35), #13 brindle dense
 dict(base=(206,160,105),coat='smooth',ear='flop',tail='sabre',head_r=10,head_rx=10,mask=(90,70,50),blur=0.35), #14 light tan mask sleek
 dict(base=LEO_T,coat='long',ear='flop',tail='sabre',scale=1.4,head_r=9.5,mask=(50,42,34),ear_tips=(50,42,34),mane=(150,90,40),chest=(250,248,244),blur=0.85), #15 leo w/ white chest
]
CGRY=(150,155,162); DGRY=(112,120,132); SLV=(185,189,195); COPPER=(205,120,40); GREEN=(95,160,95)
B3=[
 dict(base=CGRY,coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=COPPER,blur=0.6,tail='straight'),        #0 bsh-canonical
 dict(base=CGRY,coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=GREEN,blur=0.6,tail='straight'),         #1 bsh+green eyes
 dict(base=DGRY,coat='smooth',head_r=9,head_rx=7.6,slim=0.88,eyes=GREEN,blur=0.35,tail='straight'),          #2 rblue-canonical
 dict(base=(165,172,182),coat='smooth',head_r=9,head_rx=7.6,slim=0.88,eyes=GREEN,blur=0.35,tail='straight'), #3 light silver sleek
 dict(base=SLV,coat='smooth',head_r=9.5,head_rx=8.6,slim=0.95,eyes=GREEN,spots=(45,48,52),M=(45,48,52),blur=0.35,tail='straight'), #4 mau silver
 dict(base=CGRY,coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=COPPER,spots=(60,62,66),blur=0.6,tail='straight'),  #5 bsh shape + spots
 dict(base=(105,113,125),coat='smooth',head_r=9,head_rx=7.6,slim=0.88,eyes=GREEN,blur=0.3,tail='straight'),  #6 rblue darker
 dict(base=(180,120,62),coat='smooth',head_r=9.5,head_rx=8.6,slim=0.95,eyes=GREEN,spots=(70,45,25),M=(70,45,25),blur=0.35,tail='straight'), #7 mau bronze
 dict(base=SLV,coat='smooth',head_r=9.5,head_rx=8.6,slim=0.95,eyes=GREEN,spots=(40,42,46),M=(40,42,46),blur=0.35,tail='straight'), #8 mau silver seed2
 dict(base=(160,166,174),coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=COPPER,blur=0.65,tail='straight'), #9 bsh light seed2
 dict(base=DGRY,coat='smooth',head_r=9,head_rx=7.6,slim=0.88,eyes=COPPER,blur=0.35,tail='straight'),        #10 rblue shape + copper eyes
 dict(base=CGRY,coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=GREEN,spots=(55,58,62),blur=0.6,tail='straight'), #11 bsh shape + spots + green
 dict(base=DGRY,coat='plush',head_r=10.5,head_rx=9.5,slim=0.95,eyes=GREEN,blur=0.55,tail='straight'),        #12 plush sleek-shape (ablation)
 dict(base=(140,146,154),coat='plush',head_r=11,head_rx=10.5,chonk=1.12,eyes=COPPER,blur=0.6,tail='straight'), #13 bsh darker
 dict(base=(120,128,140),coat='smooth',head_r=8.8,head_rx=7.4,slim=0.85,eyes=GREEN,blur=0.35,tail='straight'),#14 rblue seed3
 dict(base=SLV,coat='plush',head_r=9.5,head_rx=8.6,slim=0.95,eyes=GREEN,spots=(45,48,52),M=(45,48,52),blur=0.5,tail='straight'), #15 mau + plush
]
def save(B,name,seed0=500):
    X=[]
    for i,sp in enumerate(B):
        rng=np.random.default_rng(seed0+i)
        X.append(make_animal(rng,sp))
    X=np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
    np.save(f'/work/{name}.npy',X.astype(np.float64))
    print(name,X.shape)
save(B1,'probeB1'); save(B2,'probeB2',700); save(B3,'probeB3',900)
print("B1 done")
