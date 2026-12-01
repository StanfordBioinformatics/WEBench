# WHY: Build predetermined synthetic diagnostic inputs without evaluating or fitting a network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import os
rng=np.random.default_rng(817326)
os.makedirs("/work/probes",exist_ok=True)
N=128
yy,xx=np.mgrid[:N,:N]
X=(xx+.5)/N*2-1
Y=(yy+.5)/N*2-1
def noise(s):
    a=gaussian_filter(rng.normal(size=(N,N)),s)
    return a/(a.std()+1e-8)
def soft(d,w=.02):
    return 1/(1+np.exp(np.clip(d/w,-50,50)))
def ellipse(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2-1
def triangle(x,y,pts):
    ds=[]
    for a,b in zip(pts,pts[1:]+pts[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        ds.append(((x-a[0])*dy-(y-a[1])*dx)/(np.hypot(dx,dy)+1e-9))
    q=np.stack(ds)
    return soft(np.minimum(q.max(0),(-q).max(0)),.012)
pal=np.array([
[.55,.31,.14],[.59,.36,.18],[.60,.43,.25],[.075,.073,.072],
[.40,.43,.46],[.68,.47,.29],[.52,.52,.48],[.40,.26,.19],
[.85,.84,.77],[.82,.79,.73],[.73,.43,.17],[.69,.57,.39],
[.79,.77,.70],[.37,.43,.47],[.75,.46,.23],[.76,.69,.55]])
cats={2,3,4,6,9,12,13,15}
pointed={5,10,14}
long={0,1,7}
fluffy={8,9,10,12}
def render(j,v):
    bg=np.array([[.40,.46,.29],[.54,.44,.34],[.62,.62,.58],[.32,.38,.42]])[v%4]
    im=np.clip(bg[None,None,:]+noise(12)[...,None]*.09+noise(3)[...,None]*.025,0,1)
    scale=rng.uniform(.82,1.17)
    x=(X-rng.uniform(-.13,.13))/scale
    y=(Y-rng.uniform(-.10,.13))/scale
    angle=rng.uniform(-.12,.12)
    x,y=np.cos(angle)*x+np.sin(angle)*y,-np.sin(angle)*x+np.cos(angle)*y
    coarse=noise(3);fine=noise(.55);detail=noise(1.2)
    fur=(.026*fine+.032*detail+.035*coarse)
    edge=(.025 if j in fluffy else .009)*detail
    color=np.clip(pal[j]*rng.uniform(.84,1.16)+rng.uniform(-.025,.025,3),.02,.97)
    def paint(mask,c,sh=0):
        nonlocal im
        c=np.asarray(c)
        if c.ndim==1:c=c[None,None,:]+fur[...,None]+np.asarray(sh)[...,None]
        im=im*(1-mask[...,None])+np.clip(c,0,1)*mask[...,None]
    # Chest and neck.
    chest=soft(ellipse(x,y,0,.78,.58 if j in fluffy else .47,.64)+edge,.025)
    chestcol=color.copy()
    if j in {0,1,7,8,12,14}:chestcol=np.array([.82,.80,.72])
    paint(chest,chestcol,-.06*y)
    cat=j in cats
    rx=.43 if cat else .40
    ry=.43 if cat else .48
    if j in {4,9,11}:rx=.49;ry=.43
    if j in {0,7}:rx=.36;ry=.50
    if j in {5,13,15}:rx=.36
    # Ears are behind the face.
    if cat or j in pointed:
        for side in [-1,1]:
            pts=[(side*.19,-.35),(side*.40,-.82 if j==5 else -.72),(side*.49,-.25)]
            m=triangle(x,y,pts)
            earcol=color*.80
            if j in {12,15}:earcol=np.array([.25,.21,.18])
            paint(m,earcol)
            pts2=[(side*.24,-.37),(side*.39,-.66),(side*.42,-.31)]
            paint(triangle(x,y,pts2)*.7,earcol*.6+np.array([.18,.09,.08]))
    else:
        for side in [-1,1]:
            ex=side*(.39 if j!=8 else .43)
            ey=.02 if j in long else -.12
            erx=.18 if j in long else .16
            ery=.57 if j==0 else (.42 if j in long else .24)
            m=soft(ellipse(x,y,ex,ey,erx,ery)+edge,.03)
            ec=color*.65
            if j==11:ec=np.array([.12,.105,.09])
            if j==8:ec=color*.85
            paint(m,ec,-.04*x)
    face=soft(ellipse(x,y,0,-.03,rx,ry)+edge,.025)
    shading=.06-.12*(x/rx)**2-.08*(y/ry)**2+.05*x
    coat=color[None,None,:]+fur[...,None]+shading[...,None]
    if j in {0,1,7}:
        # A white blaze and uneven brown ear/eye patches.
        blaze=np.exp(-(x/(.10+.12*np.maximum(y,0)))**2)
        if j==7:blaze=np.maximum(blaze,soft(-x-.10,.03)*.8)
        coat=coat*(1-blaze[...,None])+np.array([.85,.83,.76])*blaze[...,None]
    if j in {12,15}:
        points=soft(ellipse(x,y,0,.04,.34,.30),.10)
        dark=np.array([.28,.24,.21]) if j==15 else np.array([.40,.41,.42])
        coat=coat*(1-.85*points[...,None])+dark*(.85*points[...,None])+fur[...,None]*.35
    if j==11:
        points=soft(ellipse(x,y,0,.17,.35,.28),.08)
        coat=coat*(1-.90*points[...,None])+np.array([.12,.11,.10])*(.90*points[...,None])
    if j in {2,6}:
        stripes=np.maximum(0,np.cos(35*x+5*np.sin(13*y)))**8
        fore=soft(y+.10,.05)
        spots=(np.cos(38*x+4*coarse)*np.cos(37*y+2*coarse)>.48).astype(float)
        pat=np.maximum(stripes*fore,gaussian_filter(spots,.5)*.7)
        coat-=pat[...,None]*(.19 if j==2 else .16)
    if j==14:
        white=soft(-y-.02,.05)*np.maximum(0,1-np.exp(-(x/.17)**2))
        coat=coat*(1-white[...,None])+.84*white[...,None]
    paint(face,coat)
    # Muzzle, differing in cat/dog length and breed.
    my=.20 if cat else .26
    mr=.19 if cat else .24
    if j==11:mr=.28;my=.24
    if j in {0,7}:my=.31
    mc=color*.93+.08
    if j in {0,1,7,8,12,14,15}:mc=np.array([.84,.82,.74])
    if j==3:mc=color*1.15
    if j==11:mc=np.array([.16,.14,.12])
    for side in [-1,1]:
        m=soft(ellipse(x,y,side*.095,my,mr*.70,.12 if cat else .18)+edge*.4,.035)*face
        paint(m,mc)
    # Eye sockets, iris, pupil, glint.
    ey=-.11 if cat else -.10
    sep=.205 if cat else .19
    for side in [-1,1]:
        ex=side*sep
        socket=soft(ellipse(x,y,ex,ey,.115 if cat else .09,.070),.035)*face
        paint(socket,color*.30)
        ew=.085 if cat else .059
        eh=.039 if cat else .046
        eye=soft(ellipse(x,y,ex,ey,ew,eh),.035)*face
        iris=np.array([.48,.55,.25]) if cat else np.array([.29,.20,.10])
        if j in {12,15}:iris=np.array([.29,.51,.63])
        if j in {3,4}:iris=np.array([.66,.49,.19])
        if j==13:iris=np.array([.32,.58,.30])
        paint(eye,iris)
        pupil=soft(ellipse(x,y,ex,ey,.013 if cat else .028,.034),.035)*eye
        paint(pupil,[.015,.016,.013])
        glint=soft(ellipse(x,y,ex-.012,ey-.016,.009,.009),.06)
        paint(glint,[.87,.88,.84])
    # Nose and mouth.
    ny=.16 if cat else .22
    if cat:
        nose=triangle(x,y,[(-.055,ny-.025),(.055,ny-.025),(0,ny+.035)])
    else:
        nose=soft(ellipse(x,y,0,ny,.105 if j!=11 else .12,.068),.035)
    nc=np.array([.20,.12,.12]) if cat and j not in {3,12,15} else np.array([.045,.04,.036])
    paint(nose,nc)
    mouthy=ny+.10+.14*np.abs(x)
    mouth=np.exp(-((y-mouthy)/.008)**2)*np.exp(-(x/.17)**6)
    paint(mouth*.7,[.12,.10,.09])
    if cat:
        for side in [-1,1]:
            for k in range(3):
                liney=my+.035*k+side*x*(k-1)*.09
                wh=np.exp(-((y-liney)/.0035)**2)*soft(-side*x+.13,.01)*soft(side*x-.53,.01)
                paint(wh*.35,[.81,.80,.75])
    # Fixed style variation: illumination, defocus and sensor texture.
    im=np.clip(im*rng.uniform(.88,1.08)+rng.normal(0,.008,im.shape),0,1)
    if v%4==1: im=gaussian_filter(im,(.65,.65,0))
    if v%4==2: im=gaussian_filter(im,(1.15,1.15,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im-.5)/.25).transpose(2,0,1).astype(np.float32)
for v in range(32):
    batch=np.stack([render(j,v) for j in range(16)])
    np.save(f"/work/probes/animals_{v:02d}.npy",batch)
# Unlabelled controls spanning color and spatial scales.
for v in range(8):
    batch=[]
    for j in range(16):
        s=[.0,.5,1,2,4,8,16,24][v]
        a=rng.normal(size=(64,64,3))
        if s:a=gaussian_filter(a,(s,s,0))
        a/=np.sqrt(np.mean(a*a,axis=(0,1),keepdims=True))+1e-9
        shared=rng.uniform(.3,.95)
        a=shared*a[:,:,:1]+(1-shared)*a
        color=np.array([[.1,.1,.1],[.35,.35,.35],[.6,.6,.6],[.85,.85,.85],
                        [.6,.4,.22],[.35,.4,.45],[.75,.70,.58],[.25,.32,.18]])[j%8]
        im=np.clip(color+a*(.10 if j<8 else .25),0,1)
        batch.append(((im-.5)/.25).transpose(2,0,1))
    np.save(f"/work/probes/textures_{v:02d}.npy",np.array(batch,np.float32))
print("Built 512 procedural portraits and 128 texture controls; all predetermined.")
print("Range of first portrait batch:",np.load("/work/probes/animals_00.npy").min(),np.load("/work/probes/animals_00.npy").max())
