# WHY: tabulate pass 1 (within-group winners/gaps) and build three more probe batches (b-typical prototypes,
# colour sweeps, random diverse scenes) to test whether any non-target breed can still win in any group.
import numpy as np, json, sys
sys.path.insert(0,'/work')
import render as R
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}; K = {'A':10,'B':7,'C':11}
d = np.load('/work/pass_1.npz'); print(list(d.keys()))
Z = d[list(d.keys())[0]]; desc = json.load(open('/work/in1_desc.json'))
def table(Z,desc):
    for z,ds in zip(Z,desc):
        top = np.argsort(-z)[:3]
        s = '%-44s top: %s |'%(ds[:44], ', '.join('%s %.1f'%(names[t],z[t]) for t in top))
        for g,idx in groups.items():
            k = K[g]; bs=[j for j in idx if j!=k]; bb = max(bs,key=lambda j:z[j])
            s += ' %s: k-bestb=% .1f (%s)'%(g, z[k]-z[bb], names[bb])
        print(s)
table(Z,desc)

# anisotropic texture helper (vertical streaks for long hair)
def pink_aniso(shape, beta, a, rng):
    h,w = shape
    fy = np.fft.fftfreq(h)[:,None]; fx = np.fft.fftfreq(w)[None,:]
    f = np.sqrt(fx**2+(a*fy)**2); f[0,0]=1.0
    spec = (rng.standard_normal((h,w))+1j*rng.standard_normal((h,w)))/f**(beta/2.0); spec[0,0]=0
    n = np.real(np.fft.ifft2(spec)); return (n-n.mean())/n.std()

BLACK=(22,22,24); GREY=(112,122,138); PINK=(214,172,158); WHITE=(238,238,232); WHEAT=(212,176,122); FAWN=(188,128,70)
BRINDLE=(68,50,38); RED=(150,92,60); CREAM=(232,216,186); GRASS=(72,122,52); BEIGE=(182,164,144); DARK=(58,50,52); WOOD=(150,110,72)
SNOW=(222,230,242); SKY=(120,160,220); SOFA=(90,40,40); BLANKET=(70,90,140); LGREY=(190,190,190); BLUEG=(118,120,132)
def build(seed, specs, fname):
    rng = np.random.default_rng(seed); imgs=[]; ds=[]
    for dsc,fn in specs:
        imgs.append(fn(rng)); ds.append(dsc)
    X = np.stack([R.to_x(im) for im in imgs]).astype(np.float64)
    assert np.isfinite(X).all() and np.abs(X).max()<=2.0001
    np.save(fname+'.npy',X); json.dump(ds,open(fname+'_desc.json','w')); print(fname, X.shape)
# batch 2: b-typical prototypes
specs2 = [
 ('black cat large on dark sofa, yellow eyes', lambda r: R.animal('cat',BLACK,SOFA,r,eye=(225,185,40),fur_amp=0.3,scale=1.3)),
 ('black cat on wood floor, green eyes', lambda r: R.animal('cat',(30,28,28),WOOD,r,eye=(140,180,80),fur_amp=0.15)),
 ('black cat face closeup on light grey', lambda r: R.animal('cat',BLACK,LGREY,r,eye=(225,185,40),fur_amp=0.3,scale=2.0,dy=18)),
 ('sphynx pink-grey wrinkled on blue blanket', lambda r: R.animal('cat',(200,168,160),BLANKET,r,eye=(110,160,190),fur_amp=0.09,fur_beta=2.5,scale=1.3,ear=(215,150,145),nose=(190,120,120))),
 ('british shorthair blue-grey round face, copper eyes, white bg', lambda r: R.animal('cat',(120,126,140),(235,235,235),r,eye=(205,125,40),fur_amp=0.08,scale=1.5,dy=8)),
 ('sphynx face closeup on beige', lambda r: R.animal('cat',(222,180,168),BEIGE,r,eye=(120,170,200),fur_amp=0.07,fur_beta=2.5,scale=2.0,dy=18,ear=(228,160,150),nose=(200,130,130))),
 ('AmBulldog white face closeup, brown ear patch, on grass', lambda r: R.animal('dog',WHITE,GRASS,r,fur_amp=0.04,fur_beta=0.6,scale=1.8,dy=14,ear=(150,100,60),muzzle=(242,225,222),nose=(50,35,35))),
 ('AmBulldog white dog on wood indoor', lambda r: R.animal('dog',WHITE,WOOD,r,fur_amp=0.04,fur_beta=0.6,patch=((140,95,60),1.1),muzzle=(240,228,224),nose=(60,40,40))),
 ('boxer fawn face closeup black muzzle on grey', lambda r: R.animal('dog',FAWN,LGREY,r,fur_amp=0.06,fur_beta=0.6,scale=1.8,dy=14,muzzle=(28,24,22),ear=(120,80,45))),
 ('pit bull blue-grey white chest on grass', lambda r: R.animal('dog',BLUEG,GRASS,r,fur_amp=0.05,fur_beta=0.6,chest=(238,236,232),muzzle=(150,150,158))),
 ('boxer brindle white chest/muzzle on beige', lambda r: R.animal('dog',(110,75,45),BEIGE,r,fur_amp=0.22,fur_beta=0.5,chest=(240,238,232),muzzle=(240,236,230))),
 ('samoyed white fluffy large on snow', lambda r: R.animal('dog',(246,246,244),SNOW,r,fur_amp=0.05,fur_beta=1.8,scale=1.4,ear=(240,240,236))),
 ('samoyed face closeup on blue sky', lambda r: R.animal('dog',(246,246,244),SKY,r,fur_amp=0.05,fur_beta=1.8,scale=2.0,dy=16)),
 ('great pyrenees white large dog on grass, tan ears', lambda r: R.animal('dog',(240,238,230),GRASS,r,fur_amp=0.06,fur_beta=1.8,scale=1.2,ear=(215,195,160))),
 ('havanese black&white long hair on sofa', lambda r: R.animal('dog',(235,232,226),SOFA,r,fur_amp=0.10,fur_beta=2.0,patch=((30,28,28),0.3),ear=(35,30,30))),
 ('havanese white long hair indoor beige', lambda r: R.animal('dog',(240,234,222),BEIGE,r,fur_amp=0.10,fur_beta=2.0,ear=(225,210,185))),
]
build(202,specs2,'/work/in2')
# batch 3: sweeps. 8 cat scenes with fur grey level, 8 dog scenes with fur colours
specs3=[]
for gl in [14,40,70,100,130,170,210,245]:
    col=(gl,gl,min(255,gl+6))
    specs3.append(('cat fur grey level %d on beige'%gl, (lambda c: (lambda r: R.animal('cat',c,BEIGE,np.random.default_rng(77),eye=(200,180,60),fur_amp=0.15)))(col)))
dogcols=[('white',(242,242,238)),('cream',(232,216,186)),('wheat',(212,176,122)),('fawn',(188,128,70)),('red',(150,92,60)),('brown',(100,70,48)),('dark',(55,42,36)),('black',(24,23,24))]
for nm,col in dogcols:
    specs3.append(('dog fur %s on grass'%nm, (lambda c: (lambda r: R.animal('dog',c,GRASS,np.random.default_rng(78),fur_amp=0.10,fur_beta=1.0)))(col)))
build(303,specs3,'/work/in3')
# batch 4: random diverse scenes
furpal=[BLACK,GREY,PINK,WHITE,WHEAT,FAWN,BRINDLE,RED,CREAM,BLUEG,(160,160,160),(90,90,95),(200,150,100),(245,245,245),(40,35,30),(180,140,110)]
bgpal=[GRASS,BEIGE,DARK,WOOD,SNOW,SKY,SOFA,BLANKET,LGREY,(40,70,40),(200,180,150),(110,110,110),(230,220,200),(30,30,35),(150,170,120),(170,120,90)]
specs4=[]
rr=np.random.default_rng(4040)
for i in range(16):
    kind = 'cat' if rr.random()<0.5 else 'dog'
    fur = tuple(np.clip(np.array(furpal[rr.integers(len(furpal))])+rr.normal(0,10,3),5,250))
    bg = tuple(np.clip(np.array(bgpal[rr.integers(len(bgpal))])+rr.normal(0,10,3),5,250))
    sc = float(rr.uniform(0.8,2.0)); fa=float(rr.uniform(0.04,0.3)); fb=float(rr.uniform(0.4,2.2)); dy=float(rr.uniform(-4,16)); dx=float(rr.uniform(-8,8))
    eye = (225,185,40) if kind=='cat' else (30,25,20)
    specs4.append(('rand %s fur(%d,%d,%d) bg(%d,%d,%d) sc%.1f'%(kind,*fur,*bg,sc), (lambda k,f,b,s,a,be,y,x,e: (lambda r: R.animal(k,f,b,r,eye=e,fur_amp=a,fur_beta=be,scale=s,dy=y,dx=x)))(kind,fur,bg,sc,fa,fb,dy,dx,eye)))
build(404,specs4,'/work/in4')
