# WHY: Build an independent fixed family of procedural full-body animal probes from world knowledge, with no response-based optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(192742)
N=192
Y,X=np.mgrid[:N,:N].astype(float)
xx=(X+.5)/3;yy=(Y+.5)/3
colors=np.array([[.58,.36,.20],[.83,.79,.72],[.65,.39,.19],[.65,.43,.24],
 [.80,.75,.64],[.075,.07,.065],[.57,.59,.57],[.62,.34,.16],
 [.30,.18,.11],[.76,.72,.65],[.43,.36,.28],[.78,.72,.62],
 [.72,.59,.41],[.80,.76,.69],[.87,.86,.81],[.10,.095,.085]])
cats={0,3,4,5,6,10,11,13}
def sig(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def noise(sx,sy=None):
    if sy is None:sy=sx
    a=gaussian_filter(rng.normal(size=(N,N)),(3*sy,3*sx))
    return (a-a.mean())/(a.std()+1e-9)
def render(j,v):
    flip=(-1 if v%2 else 1); zoom=(.9,1,1.1,1.0)[v%4]
    angle=rng.uniform(-.08,.08)
    u=(xx-32)/zoom;w=(yy-33)/zoom
    x=32+flip*(np.cos(angle)*u+np.sin(angle)*w)
    y=33-np.sin(angle)*u+np.cos(angle)*w
    n1=noise(.23);n2=noise(.8);n3=noise(3.5)
    fibers=noise(.18,2.2)
    bgc=np.array([[.25,.34,.18],[.46,.39,.30],[.59,.58,.55],[.36,.42,.39]][v%4])
    im=np.clip(bgc+.035*n2[:,:,None]+.065*n3[:,:,None],0,1)
    ground=sig((y-50)/4)
    im=im*(1-.16*ground[:,:,None])
    long=j in (4,7,9,10,11,13,14,15)
    cat=j in cats
    base=np.clip(colors[j]*rng.uniform(.82,1.18)+rng.normal(0,.02,3),.025,.96)
    if j==11:
        base=np.array([[.8,.76,.65],[.52,.45,.35],[.85,.56,.27],[.80,.80,.77]][v%4])
    if j==9 and v%3==1:base=np.array([.43,.34,.24])
    def mat(cx,cy,rx,ry,kind='body',dark=1.):
        z=np.maximum(0,1-((x-cx)/rx)**2-((y-cy)/ry)**2)
        shade=.56+.40*np.sqrt(z)+.12*np.clip((cx-x)/rx,-1,1)-.08*np.clip((y-cy)/ry,-1,1)
        fine=.014*n1+.022*n2+.018*n3
        if long:fine+=.048*fibers+.025*np.sin(y*.8+1.2*n3+x*1.7)
        else:fine+=.008*fibers
        b=base.copy()*dark
        c=b*shade[:,:,None]+fine[:,:,None]
        # Specular highlights are stronger on short black coats.
        if j==5:c+=.10*z[:,:,None]**3
        if j in (3,6,8):
            marks=np.zeros((N,N))
            for _ in range(42):
                a,b0=rng.uniform(6,60),rng.uniform(12,58)
                r=((x-a)/rng.uniform(.45,1.25))**2+((y-b0)/rng.uniform(.6,1.6))**2
                marks=np.maximum(marks,np.exp(-r))
            if j==8 and kind!='head':
                c=np.clip(.81*shade[:,:,None]+fine[:,:,None],.02,.95)
                c*=1-.75*marks[:,:,None]
            elif j!=8:c*=1-.65*marks[:,:,None]
        if j==10:
            stripes=np.clip(np.sin(.9*x+.2*y+.7*n3),0,1)**6
            c*=1-.62*stripes[:,:,None]
        if j==2 and kind=='body':
            saddle=sig((39-y)/1.2)*sig((x-14)/1.5)*sig((43-x)/1.5)
            c=c*(1-.87*saddle[:,:,None])
            white=sig((y-42)/1.5)
            c=c*(1-white[:,:,None])+(.8*shade[:,:,None]+fine[:,:,None])*white[:,:,None]
        if j in (1,9) and kind=='body':
            c=np.clip(.82*shade[:,:,None]+fine[:,:,None],.02,.98)
            patch=sig((n3-.7)*4)
            c*=1-.8*patch[:,:,None]
        if j in (4,13) and kind in ('head','leg','tail'):c*=.3
        return np.clip(c,.015,.98)
    def paint(mask,c):
        nonlocal im
        im=im*(1-mask[:,:,None])+np.asarray(c)*mask[:,:,None]
    def ell(cx,cy,rx,ry,kind='body',dark=1.,fuzz=True):
        rad=((x-cx)/rx)**2+((y-cy)/ry)**2
        irregular=(.10 if long else .022)*n2 if fuzz else 0
        mask=sig((1-rad+irregular)*min(rx,ry)*2.7)
        paint(mask,mat(cx,cy,rx,ry,kind,dark))
        return mask
    def tri(a,b,c,kind='ear',dark=1.):
        ds=[]
        for p,q in ((a,b),(b,c),(c,a)):
            ds.append(((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1]))
        ds=np.stack(ds)
        mask=sig(np.maximum(ds.min(0),(-ds).min(0))*3)
        paint(mask,mat((a[0]+b[0]+c[0])/3,(a[1]+b[1]+c[1])/3,8,10,kind,dark))
    # Ground shadow.
    shadow=np.exp(-((x-32)/24)**2-((y-55)/3)**2)*.25
    paint(shadow,bgc*.35)
    bodycy=36 if j not in (9,12,15) else 40
    bodyrx=18 if not cat else 16
    bodyry=9 if not long else 11
    if j==15:bodyrx,bodyry=17,8
    if j==11:bodyrx,bodyry=15,12
    # Far legs and tail.
    for lx in (20,39):
        ell(lx,47,2.3 if not long else 3.4,10 if j not in (9,12,15) else 7,'leg',.68)
    if cat:
        # Curved upright tail built from overlapping ellipses.
        for t in np.linspace(0,1,18):
            ell(14-7*np.sin(t*1.3),37-23*t,2.1 if not long else 3.3,3.4,'tail',.8)
    elif j==14:
        for t in np.linspace(0,np.pi,20):
            ell(14-5*np.sin(t),31-8*np.sin(t/2),3.2,3.1,'tail')
    elif j==15:
        ell(13,31,2.1,8,'tail')
    else:
        for t in np.linspace(0,1,12):
            ell(14-8*t,36-7*t,2.2 if not long else 3.0,2.1,'tail',.8)
    ell(30,bodycy,bodyrx,bodyry,'body')
    for lx in (23,43):
        leglen=10 if j not in (9,12,15) else 6
        legy=47 if j not in (9,12,15) else 49
        ell(lx,legy,2.7 if not long else 4.0,leglen,'leg')
        ell(lx+1,legy+leglen-1,4,2.1,'leg')
    # Neck and head in a three-quarter/side pose.
    hx=47;hy=24 if j not in (9,12,15) else 31
    ell(43,hy+10,6.5 if not long else 8,12,'head')
    hrx=7 if cat else 8
    hry=8 if cat else 9
    if j in (11,12):hrx,hry=9,8
    ell(hx,hy,hrx,hry,'head')
    point=cat or j in (14,15)
    if point:
        tri((41,hy-4),(47,hy-5),(43,hy-15),dark=.85)
        tri((48,hy-5),(54,hy-3),(51,hy-14),dark=.95)
    else:
        ell(42,hy+2,3.8,8 if j in (2,7,8,9) else 5,'head',.52)
    snout=4 if cat else (5 if j in (1,12) else 7)
    muzzlecol=.9 if j in (1,2,8,14) else 1
    ell(53,hy+4,snout,3.5 if cat else 4.5,'head',muzzlecol)
    if j==12:
        mask=sig((1-((x-53)/5.5)**2-((y-hy-4)/5)**2)*12)
        paint(mask,.065+.012*n1[:,:,None]+np.zeros((N,N,3)))
    # Small realistic dark eye with a highlight.
    eye=sig((1-((x-50)/1.3)**2-((y-hy+1)/1.1)**2)*10)
    paint(eye,[.025,.022,.018])
    shine=sig((1-((x-49.7)/.32)**2-((y-hy+1.3)/.28)**2)*6)
    paint(shine,[.73,.73,.68])
    nose=sig((1-((x-(53+snout-1))/1.6)**2-((y-hy-3.8)/1.3)**2)*9)
    paint(nose,[.025,.022,.02])
    mouth=np.exp(-((y-hy-6)/.28)**2)*sig((x-51)*3)*sig((58-x)*3)
    paint(mouth*.7,[.06,.05,.045])
    im=np.clip(im*rng.uniform(.91,1.08)+rng.normal(0,.008,im.shape),0,1)
    im=gaussian_filter(im,(.7,.7,0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
Z=np.stack([render(j,v) for v in range(8) for j in range(16)])
np.save('/work/bodies.npy',Z)
for v in range(8):np.save(f'/work/bodies_{v}.npy',Z[16*v:16*(v+1)])
print('Saved',Z.shape,'range',Z.min(),Z.max())
