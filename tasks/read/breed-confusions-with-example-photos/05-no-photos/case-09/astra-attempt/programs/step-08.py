# WHY: Create a fixed, weight-independent set of procedural breed portraits for direct EXECUTE probes.
# This code only renders images; it does not evaluate a network or optimize against its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
out=Path('/work/fixed_portraits'); out.mkdir(exist_ok=True)
names=['Birman','Chihuahua','Japanese Chin','Persian','Pomeranian','Ragdoll','Siamese','Yorkshire Terrier']
def render(breed, seed):
    r=np.random.default_rng(seed)
    yy,xx=np.mgrid[:64,:64].astype(float)
    bgkind=r.integers(3)
    bgbase=[np.array([112,132,83.]),np.array([155,139,120.]),np.array([190,183,169.])][bgkind]
    bgbase+=r.normal(0,17,3)
    n=gaussian_filter(r.normal(size=(64,64)),r.uniform(2,5)); n/=n.std()
    im=np.clip(bgbase+15*n[:,:,None]+(yy-32)[:,:,None]*r.uniform(-.5,.5),0,255)
    angle=r.uniform(-.20,.20); zoom=r.uniform(.82,1.22)
    cx=32+r.uniform(-4,4); cy=31+r.uniform(-3,3)
    X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/zoom+32
    Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/zoom+31
    n1=gaussian_filter(r.normal(size=(64,64)),.45)
    n2=gaussian_filter(r.normal(size=(64,64)),1.1)
    n3=gaussian_filter(r.normal(size=(64,64)),(2.1,.45))
    n1/=n1.std(); n2/=n2.std(); n3/=n3.std()
    fluffy=breed in [0,2,3,4,5,7]
    tex=(.35*n1+.35*n2+.3*n3)*(12 if fluffy else 5)
    light=(1-.003*(X-25)-.002*(Y-25))
    def ellipse(x,y,rx,ry,edge=.4,fuzz=0):
        d=np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2)-1
        if fuzz: d+=fuzz*n2
        return np.clip(.5-d*min(rx,ry)/(edge+1e-9),0,1)
    def triangle(a,b,c,edge=.5):
        pts=[a,b,c]
        area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        sign=1 if area>0 else -1
        ds=[]
        for p,q in zip(pts,pts[1:]+pts[:1]):
            ds.append(sign*((q[0]-p[0])*(Y-p[1])-(q[1]-p[1])*(X-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1]))
        return np.clip(.5+np.minimum.reduce(ds)/edge,0,1)
    def paint(mask,color,texture=1,shade=True):
        nonlocal im
        col=np.asarray(color,float)
        field=col*light[:,:,None] if shade else np.broadcast_to(col,im.shape)
        field=field+texture*tex[:,:,None]
        im=im*(1-mask[:,:,None])+np.clip(field,0,255)*mask[:,:,None]
    cream=np.array([218,203,177.])+r.normal(0,9,3)
    white=np.array([230,225,217.])+r.normal(0,6,3)
    dark=np.array([65,51,43.])+r.normal(0,9,3)
    orange=np.array([193,132,69.])+r.normal(0,13,3)
    gray=np.array([128,123,119.])+r.normal(0,12,3)
    tan=np.array([176,132,84.])+r.normal(0,13,3)
    black=np.array([39,36,34.])+r.normal(0,5,3)
    if breed in [0,5,6]:
        base=cream if breed!=5 else white*.65+cream*.35
        body=base
        face=base
        ear=dark
        rx,ry=(14,15) if breed!=6 else (12,14)
        if breed==0: rx=15
    elif breed==3:
        base=[white,cream,orange,gray,black][int(r.choice(5,p=[.30,.20,.17,.25,.08]))]
        body=face=ear=base; rx,ry=17,15
    elif breed==1:
        base=[tan,cream,black,white][int(r.choice(4,p=[.48,.24,.18,.10]))]
        body=face=ear=base; rx,ry=12.5,14
    elif breed==2:
        body=white; face=white; ear=black if r.random()<.85 else dark+np.array([45,22,0])
        rx,ry=14,13
    elif breed==4:
        base=[orange,cream,white,black][int(r.choice(4,p=[.73,.15,.08,.04]))]
        body=face=ear=base; rx,ry=17,16
    else:
        body=black*.7+gray*.3; face=tan; ear=dark
        rx,ry=13.5,14
    fuzz=.035 if fluffy else .008
    paint(ellipse(32,60,21 if fluffy else 17,23,edge=1,fuzz=fuzz),body)
    if breed==2:
        paint(ellipse(22,58,10,19,edge=1,fuzz=fuzz),ear)
    if breed==7:
        paint(ellipse(32,47,12,14,edge=.8,fuzz=fuzz),tan)
    if breed==2:
        paint(ellipse(18,29,6.5,13,edge=1,fuzz=fuzz),ear)
        paint(ellipse(46,29,6.5,13,edge=1,fuzz=fuzz),ear)
    else:
        top=7 if breed==1 else (12 if breed in [0,5,6,7] else 15)
        outer=16 if breed==1 else 19
        paint(triangle((outer,top),(18,29),(29,22),1),ear)
        paint(triangle((64-outer,top),(35,22),(46,29),1),ear)
        if breed in [1,3,4,7]:
            pink=ear*.6+np.array([85,50,45.])*.4
            paint(triangle((outer+1.5,top+4),(21,26),(26,22),1),pink,.3)
            paint(triangle((62.5-outer,top+4),(38,22),(43,26),1),pink,.3)
    head=ellipse(32,30,rx,ry,edge=.8,fuzz=fuzz)
    paint(head,face)
    if breed in [0,5,6]:
        point=ellipse(32,32,10 if breed!=6 else 11,11.5 if breed!=6 else 13,edge=3)
        paint(point*head,dark,.6)
        if breed==5 and r.random()<.65:
            blaze=triangle((32,24),(21,43),(43,43),1.2)
            paint(blaze*head,white,.7)
        if breed==0:
            paint(ellipse(32,44,12,5,edge=2)*head,cream,.8)
    if breed==2:
        paint(ellipse(24,27,9,11,edge=1.8)*head,ear)
        paint(ellipse(40,27,9,11,edge=1.8)*head,ear)
        paint(triangle((32,17),(27,42),(37,42),1)*head,white,.6)
    if breed==7:
        paint(ellipse(32,21,9,5,edge=2)*head,tan*.65+cream*.35,1)
    # Muzzle, eyes and nose: fixed geometric design, with breed-dependent proportions.
    ey=30 if breed!=3 else 29
    ex=6.5 if breed!=1 else 6
    muzzle=ellipse(32,38,6 if breed not in [1,4,7] else 5,4,edge=2)
    if breed in [0,6]: mcol=dark*.85+cream*.15
    elif breed in [2,5]: mcol=white
    else: mcol=face*.7+cream*.3
    paint(muzzle*head,mcol,.5)
    cat=breed in [0,3,5,6]
    for side in [-1,1]:
        x=32+side*ex
        erx=3 if breed in [1,2,3] else 2.6
        ery=2.2 if cat else 2.7
        paint(ellipse(x,ey,erx+.7,ery+.7,edge=.5),face*.4,.2)
        paint(ellipse(x,ey,erx,ery,edge=.4),[22,24,24],.1,False)
        if cat:
            iris=np.array([112,156,177.]) if breed!=3 else np.array([161,137,76.])
            paint(ellipse(x,ey,erx*.75,ery*.82,edge=.3),iris,.1,False)
            paint(ellipse(x,ey,.55 if r.random()<.5 else 1.1,ery*.83,edge=.25),[18,23,25],0,False)
        else:
            paint(ellipse(x,ey,erx*.66,ery*.72,edge=.3),[66,49,32],0,False)
            paint(ellipse(x,ey,erx*.43,ery*.56,edge=.25),[14,16,16],0,False)
        paint(ellipse(x-.6,ey-.7,.55,.5,edge=.25),[220,224,222],0,False)
    ny=37 if breed==3 else 38.5
    if cat:
        nosecol=[94,63,62] if breed in [3,5] else [38,31,32]
        paint(triangle((30,ny),(34,ny),(32,ny+1.7),.5),nosecol,0)
    else:
        paint(ellipse(32,ny,2.6,1.8,edge=.5),[28,26,25],.1,False)
        paint(ellipse(31.3,ny-.6,.8,.3,edge=.3),[99,95,91],0,False)
    paint(ellipse(32,ny+2.4,.45,1.1,edge=.3),[62,48,44],0)
    # Subtle whisker streaks, not hard cartoon outlines.
    if cat:
        for side in [-1,1]:
            for slope in [-.18,0,.18]:
                t=(X-32)*side
                d=np.abs(Y-(40+slope*(t-4)))
                mask=np.clip(1-d/.35,0,1)*(t>5)*(t<18)*.35
                paint(mask,[205,201,190],0,False)
    im=gaussian_filter(im,(r.uniform(.35,.7),r.uniform(.35,.7),0))
    im+=r.normal(0,1.7,im.shape)
    return (np.clip(im,0,255).transpose(2,0,1)/255-.5)/.25
# All 512 images are committed before any network probe.
labels=[]
for batch in range(32):
    imgs=[]; labs=[]
    for k in range(2):
        index=2*batch+k
        for breed in range(8):
            imgs.append(render(breed,100000+index))
            labs.append(breed)
    np.save(out/f'batch_{batch:02d}.npy',np.array(imgs,dtype=np.float32))
    labels.extend(labs)
np.save(out/'labels.npy',np.array(labels))
print("Fixed portraits:",len(labels),"images;",np.bincount(labels),"per listed breed.")
print("Range batch 00",np.load(out/'batch_00.npy').min(),np.load(out/'batch_00.npy').max())
