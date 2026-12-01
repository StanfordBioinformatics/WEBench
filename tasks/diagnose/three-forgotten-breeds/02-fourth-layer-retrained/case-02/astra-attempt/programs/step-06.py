# WHY: Construct a predetermined synthetic portrait panel from breed descriptions, without using network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
S=192
Y,X=np.mgrid[:S,:S].astype(float)
X=(X+.5)/3; Y=(Y+.5)/3
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-50,50)))
def ell(x,y,rx,ry,edge=.10):
    return sigmoid((1-((X-x)/rx)**2-((Y-y)/ry)**2)/edge)
def tri(a,b,c,soft=.35):
    vals=[]
    for p,q in [(a,b),(b,c),(c,a)]:
        vals.append(((q[0]-p[0])*(Y-p[1])-(q[1]-p[1])*(X-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1]))
    v=np.stack(vals)
    return np.maximum(sigmoid(v.min(0)/soft),sigmoid((-v).min(0)/soft))
def portrait(j,v):
    rng=np.random.default_rng(24071+v*103+j*2701)
    cat=j in [2,3,5,9,10,14,15]
    xx=rng.uniform(-2,2); yy=rng.uniform(-2,2)
    cx=32+xx; cy=32+yy
    sc=rng.uniform(.85,1.1)
    # Coordinate warping keeps the handcrafted morphology consistent.
    global X,Y
    X0,Y0=X,Y
    X=(X0-cx)/sc+32; Y=(Y0-cy)/sc+32
    bg=rng.uniform(.2,.7,3)
    if v%3==0: bg=np.array([.30,.40,.25])+rng.normal(0,.05,3)
    noise=gaussian_filter(rng.normal(size=(S,S)),rng.uniform(9,24))
    noise=noise/(noise.std()+1e-8)
    im=np.clip(bg+noise[...,None]*.07,0,1)
    grain=gaussian_filter(rng.normal(size=(S,S)),.7)
    grain/=grain.std()
    coarse=gaussian_filter(rng.normal(size=(S,S)),4)
    coarse/=coarse.std()
    shade=np.clip(.90+.10*(32-X)/30+.10*(30-Y)/35,.6,1.2)
    fur=.025*grain+.025*coarse
    def paint(mask,col,texture=1):
        nonlocal im
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(S,S,3))
        col=np.clip(col*shade[...,None]+(fur*texture)[...,None],.006,.99)
        im=im*(1-mask[...,None])+col*mask[...,None]
    cream=np.array([.86,.81,.69]); white=np.array([.91,.90,.85])
    tan=np.array([.60,.35,.16]); brown=np.array([.27,.16,.10]); black=np.array([.075,.065,.06])
    gray=np.array([.43,.46,.48])
    base={0:tan,1:tan,2:cream,3:black,4:tan,5:np.array([.59,.58,.53]),
          6:white,7:brown,8:cream,9:np.array([.46,.35,.24]),10:gray,
          11:tan,12:black,13:np.array([.72,.40,.18]),14:cream,15:np.array([.65,.50,.46])}[j]
    base=np.clip(base+rng.normal(0,.025,3),.025,.97)
    head_rx=16 if cat else 14.5
    head_ry=17 if cat else 20
    if j in [4,14,15]: head_rx-=2
    if j in [0,11]: head_rx+=3
    if j==9: head_ry+=2
    tex=0.4 if j==15 else (1.8 if j in [2,8,9,12] else 1)
    paint(ell(32,65,22 if j!=4 else 17,25,.08),base,tex)
    if j in [0,1,6,7,11,13,14,2,8]:
        paint(ell(32,61,13,20,.15),cream if j in [2,14] else white,tex)
    pointed=cat or j in [4,12,13]
    if pointed:
        top=3 if j in [4,15] else (8 if j in [12,13] else 5)
        outer=12 if j in [4,15] else 15
        ecol=brown if j in [2,14] else base*.9
        for s in [-1,1]:
            pts=((32+s*(32-outer),top),(32+s*21,28),(32+s*6,22))
            paint(tri(*pts),ecol,tex)
            ip=((32+s*(31-outer),top+5),(32+s*17.5,25),(32+s*9,22))
            ic=np.array([.48,.29,.27]) if j==15 else (base*.60+np.array([.15,.055,.05]))
            paint(tri(*ip),ic,.4)
    else:
        erx=8 if j in [0,8,11] else 6.5
        ery=21 if j==0 else (17 if j in [6,8] else 14)
        ecol=base*.65 if j not in [1,11] else brown
        for s in [-1,1]:
            paint(ell(32+s*(head_rx+1),32,erx,ery,.10),ecol,tex*1.5)
    head=ell(32,32,head_rx,head_ry,.075 if j not in [8,9,12] else .14)
    paint(head,base,tex)
    if j in [2,14]:
        mask=ell(32,34,12 if j==2 else 11,13,.20)*head
        paint(mask,brown if j==14 else brown*.8,tex)
    if j in [0,1,11]:
        for s in [-1,1]:
            paint(ell(32+s*10,25,8,13,.18)*head, brown if j==11 else base*.85,tex)
        blaze=np.exp(-((X-32)/(2.5+.12*np.maximum(Y-15,0)))**2)*head
        paint(blaze,white,tex)
    if j in [5,9]:
        # Tabby forehead and cheek stripes, with spots on the Egyptian Mau.
        pattern=np.zeros((S,S))
        for x in [24,28,32,36,40]:
            pattern+=np.exp(-((X-x-.10*(Y-20))/.65)**2)*np.exp(-((Y-19)/9)**2)
        for s in [-1,1]:
            for y in [28,33,38,43]:
                pattern+=np.exp(-((Y-y+s*.25*(X-32))/.65)**2)*ell(32+s*12,y,7,6,.2)
        if j==5:
            speck=gaussian_filter(rng.normal(size=(S,S)),2.5)
            speck/=speck.std()
            pattern=np.maximum(pattern,sigmoid((speck-1.45)*8)*.7)
        paint(np.minimum(pattern,1)*head,base*.40,tex)
    if j==6:
        flecks=gaussian_filter(rng.normal(size=(S,S)),2)
        flecks/=flecks.std()
        paint(sigmoid((flecks-1.1)*9)*head,black if v%2==0 else brown,tex)
        for s in [-1,1]:
            paint(ell(32+s*11,23,7,8,.2)*head,base*.35 if v%2==0 else tan,tex)
    if j==7:
        if v%2==0: paint(np.exp(-((X-32)/2.6)**2)*head,white,tex)
    if j==13:
        for s in [-1,1]:
            paint(ell(32+s*8,40,10,8,.22)*head,cream,tex)
    if j==15:
        for y in [17,20,23]:
            line=np.exp(-((Y-y-.018*(X-32)**2)/.38)**2)*ell(32,20,10,8,.3)
            paint(line*.38,base*.55,0)
    # Muzzle and eyes.
    muzzle_col=base*.93
    if j in [0,1,6,11,13]: muzzle_col=white
    if j in [2,14]: muzzle_col=brown*.85
    if j==12: muzzle_col=base*1.4
    if not cat:
        paint(ell(32,42,8.7 if j in [0,11,12] else 7.0,7.6,.12),muzzle_col,tex)
    else:
        for s in [-1,1]:
            paint(ell(32+s*3.6,40,4.8,3.5,.17),muzzle_col*1.10,tex*.7)
    eye_y=29 if cat else 28
    sep=8 if cat else 7.5
    for s in [-1,1]:
        ex=32+s*sep
        eye_rx=3.6 if cat else 2.6
        eye_ry=2.35 if cat else 2.1
        paint(ell(ex,eye_y,eye_rx+.8,eye_ry+.65,.08),base*.35,0)
        iris=np.array([.47,.60,.25]) if cat else np.array([.32,.22,.11])
        if j in [2,14]: iris=np.array([.35,.60,.78])
        if j==3: iris=np.array([.72,.55,.12])
        if j==10: iris=np.array([.43,.66,.32])
        paint(ell(ex,eye_y,eye_rx,eye_ry,.075),iris,0)
        paint(ell(ex,eye_y,.65 if cat else 1.3,eye_ry*.95,.1),np.array([.015,.018,.018]),0)
        paint(ell(ex-.7,eye_y-.65,.55,.5,.1),np.array([.96,.96,.93]),0)
    ny=40 if cat else 40.5
    if j in [0,11,12]: ny=42
    nosecol=np.array([.19,.11,.10]) if cat and j not in [3,10] else np.array([.045,.04,.04])
    paint(ell(32,ny,2.25 if cat else 3.4,1.6 if cat else 2.5,.1),nosecol,0)
    paint(ell(31.2,ny-.65,.9,.35,.15),nosecol+.12,0)
    if cat:
        for s in [-1,1]:
            for k in [-1,0,1]:
                line=np.exp(-((Y-(41+k*2+s*.11*(X-32)))/.12)**2)
                line*=sigmoid((s*(X-32)-5))*sigmoid((18-s*(X-32)))
                paint(line*.38,np.array([.83,.82,.77]),0)
    # Independent camera-like effects, not behavior-tuned.
    im=np.clip(im*rng.uniform(.86,1.12)+rng.normal(0,.008,im.shape),0,1)
    im=gaussian_filter(im,(rng.uniform(.2,.9),rng.uniform(.2,.9),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    X,Y=X0,Y0
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float64)
out=np.stack([portrait(j,v) for v in range(16) for j in range(16)])
np.save('/work/portraits_all.npy',out)
for v in range(16): np.save(f'/work/portraits_{v:02d}.npy',out[16*v:16*v+16])
print('Saved fixed portrait panel:',out.shape,'range',out.min(),out.max())
