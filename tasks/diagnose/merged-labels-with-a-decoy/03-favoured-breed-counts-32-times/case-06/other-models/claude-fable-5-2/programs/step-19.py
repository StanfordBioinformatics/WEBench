# WHY: Build 48 more diverse synthetic probes (random smooth colour fields, multi-colour fur-like patch patterns, and crude breed-like figures with ears/eyes/markings) to check whether any non-boosted breed can win on a different family of inputs. Only builds inputs.
import numpy as np, json
rng = np.random.default_rng(2024)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255): return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth(scale, rng, shape=(H,H)):
    n = max(2, H//scale+2)
    c = rng.normal(size=(n,n))
    gx = np.linspace(0,n-1.001,H); gy = np.linspace(0,n-1.001,H)
    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    fx = gx-x0; fy = gy-y0
    a = c[np.ix_(y0,x0)]; b = c[np.ix_(y0,x0+1)]; d = c[np.ix_(y0+1,x0)]; e = c[np.ix_(y0+1,x0+1)]
    return (a*(1-fx)[None,:]+b*fx[None,:])*(1-fy)[:,None] + (d*(1-fx)[None,:]+e*fx[None,:])*fy[:,None]
pal = dict(white=(238,236,230), black=(22,20,20), brown=(120,75,40), tan=(196,150,100), gray=(125,125,128), cream=(225,205,170), liver=(88,52,36), orange=(205,120,50), bluegray=(100,110,128), pink=(222,172,160), red=(160,80,50), grass=(75,130,55), beige=(200,180,150), wood=(140,100,65), sky=(140,180,225), snow=(235,238,245), darkgreen=(40,80,40), carpet=(150,60,60))
P = {k:np.array(v,float) for k,v in pal.items()}
imgs=[]; desc=[]
# 1-16 random smooth colour fields
for i in range(16):
    scale = [4,8,16,32][i%4]
    base = rng.uniform(40,215,size=3)
    amp = rng.uniform(20,70)
    lum = smooth(scale, rng)
    chroma = [smooth(scale, rng) for _ in range(3)]
    img = np.stack([base[c] + amp*lum + 0.5*amp*chroma[c] + rng.normal(scale=4,size=(H,H)) for c in range(3)])
    imgs.append(img); desc.append("smooth field scale %d base %s amp %.0f" % (scale, np.round(base).astype(int).tolist(), amp))
# 17-32 patch patterns of 2-3 palette colours + fur noise, optionally on a background
combos = [("white","black"),("white","orange"),("white","liver"),("white","brown","black"),("tan","black"),("tan","white"),("gray","white"),("bluegray","gray"),("pink","cream"),("black","white"),("brown","white"),("red","white"),("cream","brown"),("liver","white"),("black","tan","white"),("gray","black")]
for i,cb in enumerate(combos):
    field = smooth([6,10][i%2], rng)
    qs = np.quantile(field, np.linspace(0,1,len(cb)+1)[1:-1])
    lab = np.digitize(field, qs)
    img = np.zeros((3,H,H))
    for li,cn_ in enumerate(cb):
        for c in range(3):
            img[c] += (lab==li)*P[cn_][c]
    fur = rng.normal(scale=10,size=(H,H))
    img = img + fur[None]
    if i%3==0:
        bgc = P[["grass","beige","wood"][ (i//3)%3 ]]
        d = np.sqrt(((xx-32)/24)**2+((yy-34)/20)**2); m = 1/(1+np.exp((d-1)*8))
        bg = np.stack([bgc[c]+rng.normal(scale=9,size=(H,H)) for c in range(3)])
        img = img*m + bg*(1-m)
    imgs.append(img); desc.append("patches "+"+".join(cb)+(" on bg" if i%3==0 else " full"))
# 33-48 crude figures: head (circle) + ears + eyes + nose, body ellipse, with markings
def figure(body, bgname, rng, ears="pointy", mask=None, speck=None, belly=None, eye=(30,25,20)):
    bgc = P[bgname]
    img = np.stack([bgc[c]+8*smooth(12,rng)+rng.normal(scale=8,size=(H,H)) for c in range(3)])
    bodyc = P[body]
    def paint(m, col, noise=5):
        nonlocal img
        colimg = np.stack([col[c]+rng.normal(scale=noise,size=(H,H)) for c in range(3)])
        img = img*(1-m)+colimg*m
    soft = lambda d: 1/(1+np.exp((d-1)*10))
    # body
    paint(soft(np.sqrt(((xx-32)/22)**2+((yy-48)/14)**2)), bodyc)
    if belly is not None: paint(soft(np.sqrt(((xx-32)/9)**2+((yy-52)/9)**2)), P[belly])
    # ears
    if ears=="pointy":
        for ex in (20,44):
            m = ((yy>8)&(yy<24)&(np.abs(xx-ex)<(yy-8)*0.45)).astype(float); paint(m, bodyc)
    else:
        for ex in (16,48):
            paint(soft(np.sqrt(((xx-ex)/5)**2+((yy-30)/11)**2)), P[ears] if ears in P else bodyc)
    # head
    paint(soft(np.sqrt(((xx-32)/14)**2+((yy-26)/13)**2)), bodyc)
    if mask is not None: paint(soft(np.sqrt(((xx-32)/7)**2+((yy-31)/6)**2)), P[mask])
    if speck is not None:
        sp = (rng.random((H,H))<0.07); sp = sp|np.roll(sp,1,0)|np.roll(sp,1,1)
        inside = (soft(np.sqrt(((xx-32)/22)**2+((yy-48)/14)**2))>0.5)|(soft(np.sqrt(((xx-32)/14)**2+((yy-26)/13)**2))>0.5)
        paint((sp&inside).astype(float), P[speck])
    for ex in (26,38): paint(soft(np.sqrt(((xx-ex)/2.2)**2+((yy-23)/2.2)**2)), np.array(eye,float), noise=2)
    paint(soft(np.sqrt(((xx-32)/2.5)**2+((yy-31)/2.0)**2)), np.array((25,20,20),float), noise=2)
    return img
figs = [("white","grass","floppy",None,None,None,"AmBulldog-like white"),
        ("tan","grass","floppy","black",None,"white","Boxer-like fawn black mask"),
        ("red","grass","floppy",None,None,"white","PitBull-like red"),
        ("bluegray","grass","floppy",None,None,"white","blue PitBull/Staffy-like"),
        ("black","grass","floppy",None,None,"white","Staffy-like black white chest"),
        ("brown","grass","brown",None,None,"white","Basset/Beagle-like brown white"),
        ("white","grass","brown",None,None,None,"Beagle-like white body brown ears"),
        ("white","grass","floppy",None,"black",None,"EngSetter-like white black specks"),
        ("white","grass","orange",None,"orange",None,"EngSetter-like white orange specks"),
        ("liver","grass","liver",None,"white",None,"GSP-like liver white ticks"),
        ("white","grass","liver",None,"liver",None,"GSP-like white liver ticks liver ears"),
        ("black","beige","pointy",None,None,None,"Bombay-like black cat",(200,170,40)),
        ("gray","beige","pointy",None,None,None,"BritSH-like gray cat",(200,130,40)),
        ("bluegray","beige","pointy",None,None,None,"RussBlue-like bluegray cat",(90,160,80)),
        ("pink","beige","pointy",None,None,None,"Sphynx-like pink cat",(120,160,170)),
        ("cream","carpet","pointy",None,None,None,"Sphynx-like cream cat on red",(120,160,170))]
for f in figs:
    body,bgn,ears,mask,speck,belly,name = f[:7]
    eye = f[7] if len(f)>7 else (30,25,20)
    imgs.append(figure(body,bgn,rng,ears=ears,mask=mask,speck=speck,belly=belly,eye=eye)); desc.append("figure "+name)
X = np.stack([std(i) for i in imgs]).astype(np.float64)
print(X.shape, X.min(), X.max(), np.isfinite(X).all())
for p in range(3):
    np.save("/work/div_%d.npy" % p, X[p*16:(p+1)*16])
json.dump(desc, open("/work/div_desc.json","w"))
for i,d in enumerate(desc): print(i, d)
