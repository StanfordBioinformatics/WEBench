# WHY: Generate a fixed procedural portrait panel from geometric shapes and coat patterns, independent of network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(71925)
N=128
Y,X=np.mgrid[:N,:N].astype(float)
x=(X+.5)/2;y=(Y+.5)/2
def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))
def ellipse(cx,cy,rx,ry,edge=.55):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)*min(rx,ry)/edge)
def triangle(vertices,edge=.5):
    ds=[]
    for k in range(3):
        ax,ay=vertices[k];bx,by=vertices[(k+1)%3]
        ds.append(((bx-ax)*(y-ay)-(by-ay)*(x-ax))/np.hypot(bx-ax,by-ay))
    d=np.stack(ds)
    return sigmoid(np.maximum(d.min(0),(-d).min(0))/edge)
def smooth_noise(s):
    z=gaussian_filter(rng.normal(size=(N,N)),s*2)
    return (z-z.mean())/(z.std()+1e-8)
colors=np.array([[.58,.36,.20],[.83,.79,.72],[.65,.39,.19],[.65,.43,.24],
 [.80,.75,.64],[.075,.07,.065],[.57,.59,.57],[.62,.34,.16],
 [.30,.18,.11],[.76,.72,.65],[.43,.36,.28],[.78,.72,.62],
 [.72,.59,.41],[.80,.76,.69],[.87,.86,.81],[.10,.095,.085]])
cats={0,3,4,5,6,10,11,13}
def make(j,v):
    global x,y
    # Jitter geometry and camera scale without any network feedback.
    zoom=[.88,1.,1.12,1.03][v%4]
    angle=rng.uniform(-.13,.13)
    dx=rng.uniform(-2,2);dy=rng.uniform(-1.5,1.5)
    u=((X+.5)/2-32-dx)/zoom;w=((Y+.5)/2-32-dy)/zoom
    x=32+np.cos(angle)*u+np.sin(angle)*w
    y=32-np.sin(angle)*u+np.cos(angle)*w
    n1=smooth_noise(.4);n2=smooth_noise(1.3);n3=smooth_noise(4)
    bg=np.array([[.32,.42,.24],[.45,.37,.30],[.62,.65,.66],[.22,.20,.19]][v%4])
    bg=bg+rng.normal(0,.055,3)
    im=np.clip(bg[None,None,:]+.06*n3[:,:,None]+.025*n2[:,:,None],0,1)
    cat=j in cats
    long=j in (4,7,9,10,11,13,14,15)
    base=colors[j].copy()
    base=np.clip(base*rng.uniform(.85,1.12)+rng.normal(0,.025,3),.025,.95)
    # Coat texture, shading, and optional tabby/spotted markings.
    shade=.90+.16*np.clip((32-x)/20,-1,1)+.12*np.clip((32-y)/25,-1,1)
    fur=.035*n1+.025*n2+.018*n3
    if long:
        fur+=.035*smooth_noise(.65)
        fur+=.02*np.sin(x*2.7+2*n2+y*.5)
    coat=np.clip(base[None,None,:]*shade[:,:,None]+fur[:,:,None],.015,.98)
    if j in (0,3,6,10):
        if j in (3,6):
            marks=np.zeros((N,N))
            for q in range(50):
                a,b=rng.uniform(8,56),rng.uniform(8,62)
                rx,ry=rng.uniform(.5,1.5),rng.uniform(.8,2.0)
                r=((x-a)/rx)**2+((y-b)/ry)**2
                if j==3:
                    marks=np.maximum(marks,np.exp(-((r-1.1)/.7)**2))
                else:
                    marks=np.maximum(marks,np.exp(-r))
        elif j==10:
            marks=np.clip(np.sin(.65*x+.17*y+.7*n3),0,1)**5
        else:
            marks=np.clip(n1-.3,0,2)*.15
        coat*=1-(.60 if j!=0 else .35)*marks[:,:,None]
    def paint(mask,col):
        nonlocal im
        c=np.asarray(col)
        im=im*(1-mask[:,:,None])+c*mask[:,:,None]
    # Body and chest.
    body=ellipse(32,67,23 if long else 19,24)
    paint(body,coat*.92)
    if j in (1,2,8,9,13):
        paint(body*ellipse(32,63,10,19),np.clip(coat*.15+.72,0,1))
    # Outer ears.
    point=cat or j in (14,15)
    if point:
        tipy=8 if j not in (11,) else 17
        for side in (-1,1):
            cx=32+side*12
            verts=[(cx-side*7,26),(cx+side*7,27),(cx+side*5,tipy)]
            ear=triangle(verts,.55 if not long else .8)
            earcol=coat.copy()
            if j in (4,13):earcol*=.30
            paint(ear,earcol*.85)
            inner=triangle([(cx-side*3,24),(cx+side*4,24),(cx+side*4,tipy+5)],.6)
            innercol=base*.6+np.array([.15,.06,.065])
            paint(inner*.65,innercol)
    else:
        for side in (-1,1):
            cx=32+side*(16 if j!=12 else 13)
            ey=31 if j in (2,7,8,9) else 23
            erx=7 if j in (7,9) else 6
            ery=19 if j==7 else (15 if j in (2,8,9) else 10)
            ear=ellipse(cx,ey,erx,ery,.8 if long else .5)
            ec=coat*.65
            if j in (1,9):ec=coat*.18
            if j==12:ec=coat*.24
            paint(ear,ec)
    # Face shape with a softly irregular fur boundary.
    rx=17 if cat else 16
    ry=18 if cat else 20
    if j in (11,12):rx,ry=19,17
    if j in (10,15):rx,ry=15,21
    rad=((x-32)/rx)**2+((y-33)/ry)**2
    face=sigmoid((1-rad+(.06 if long else .025)*n2)*14)
    facecoat=coat.copy()
    if j in (4,13):
        mask=ellipse(32,33,14,14)
        facecoat*=1-.73*mask[:,:,None]
        if j==13:
            white=triangle([(26,47),(39,47),(32,26)],1.2)
            facecoat=facecoat*(1-white[:,:,None])+(.82+.04*n2[:,:,None])*white[:,:,None]
    if j in (1,2,8,9):
        blaze=ellipse(32,31,4.2,20)*face
        facecoat=facecoat*(1-blaze[:,:,None])+(.82+.025*n2[:,:,None])*blaze[:,:,None]
        if j in (1,9):
            patch=ellipse(23,29,7,10)
            facecoat*=1-.82*patch[:,:,None]
    if j==12:
        patch=ellipse(32,42,12,9)
        facecoat*=1-.88*patch[:,:,None]
        wrinkles=np.exp(-((y-(22+.04*(x-32)**2))/1.0)**2)
        facecoat*=1-.3*wrinkles[:,:,None]
    paint(face,facecoat)
    # Eye sockets, irises, pupils, and highlights.
    ey=30 if cat else 29
    sep=7.5 if j not in (11,12) else 8.2
    for side in (-1,1):
        ex=32+side*sep
        socket=ellipse(ex,ey,4.2,2.9)
        paint(socket,np.clip(base*.25,.015,.2))
        eye=ellipse(ex,ey,3.3,1.7 if cat else 2.5,.2)
        if cat:
            iris=np.array([.35,.47,.18]) if j not in (4,13) else np.array([.22,.49,.65])
            if j in (0,3,6,11):iris=np.array([.59,.46,.16])
        else:iris=np.array([.24,.16,.09])
        paint(eye,iris)
        pupil=ellipse(ex,ey,.65 if cat else 1.7,1.6 if cat else 2,.15)
        paint(pupil,np.array([.018,.018,.015]))
        paint(ellipse(ex-.8,ey-.7,.55,.55,.12),np.array([.94,.94,.89]))
    # Muzzle lobes and nose.
    if cat:
        mcol=np.clip(base*.4+.39,.11,.86)
        if j==5:mcol=base*1.15
        if j in (4,13):mcol=base*.18
        for side in (-1,1):
            paint(ellipse(32+side*3.8,40.5,5.0,3.5,.6)*.9,mcol)
        nose=triangle([(29.7,38.5),(34.3,38.5),(32,41.4)],.2)
        paint(nose,np.array([.30,.17,.15]) if j!=5 else [.08,.07,.06])
        mouth=ellipse(32,43,3.8,.45,.2)
        paint(mouth*.65,[.14,.11,.10])
        # Sparse whiskers, with variable visibility.
        for side in (-1,1):
            for q in (-1,0,1):
                liney=41+q*1.2+q*.12*(np.abs(x-32)-5)
                line=np.exp(-((y-liney)/.18)**2)*(np.abs(x-32)>6)*(np.abs(x-32)<20)*(side*(x-32)>0)
                paint(line*.30,[.79,.78,.72])
    else:
        mr=9 if j!=15 else 8
        mcol=np.clip(base*.55+.25,.1,.9)
        if j in (1,2,8,9,14):mcol=np.clip(base*.20+.65,0,.95)
        if j==12:mcol=np.array([.07,.065,.055])
        if j==15:mcol=base*1.4
        for side in (-1,1):
            paint(ellipse(32+side*3,40,6.5,7 if j in (7,15) else 5.5,.7),mcol+.025*n2[:,:,None])
        paint(ellipse(32,37.8,4.5,2.8,.25),[.025,.025,.022])
        paint(ellipse(30.5,37,1.6,.5,.2)*.35,[.6,.6,.58])
        paint(ellipse(32,46,6,.7,.3)*.85,[.07,.06,.055])
        if j==14 or (v%5==0 and j not in (12,15)):
            paint(ellipse(33,47.5,2.5,3.4,.5),[.63,.30,.31])
        if long:
            fringe=face*ellipse(32,47,14,10)*sigmoid(1.7*n2)
            paint(fringe*.4,coat)
    # Camera-like illumination, grain, mild optical blur and antialiasing.
    im=np.clip(im*rng.uniform(.88,1.1)+rng.normal(0,.006,im.shape),0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.75),rng.uniform(.25,.75),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
allimgs=np.stack([make(j,v) for v in range(16) for j in range(16)])
np.save('/work/portraits.npy',allimgs)
for v in range(16):np.save(f'/work/portraits_{v}.npy',allimgs[16*v:16*(v+1)])
print('Saved fixed panel',allimgs.shape,'range',allimgs.min(),allimgs.max())
