# WHY: Build fixed diagnostic inputs from geometric shapes and general breed appearance;
# no network is evaluated and no input is optimized against network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(70217)
N=128
yy,xx=np.mgrid[:N,:N].astype(float)
xx=(xx+.5)/N; yy=(yy+.5)/N
cats={0,3,4,5,7,13,14}
base=np.array([
[.55,.35,.18],[.82,.79,.71],[.53,.30,.14],[.65,.48,.27],
[.10,.105,.10],[.43,.46,.49],[.67,.46,.29],[.57,.56,.50],
[.72,.66,.53],[.83,.81,.74],[.52,.51,.47],[.115,.105,.09],
[.13,.115,.095],[.83,.78,.67],[.40,.44,.46],[.16,.15,.13]])
def smoothnoise(s):
    z=gaussian_filter(rng.normal(size=(N,N)),s)
    return z/(z.std()+1e-8)
def tri(X,Y,a,b,c,soft=.012):
    def edge(p,q):
        return ((q[0]-p[0])*(Y-p[1])-(q[1]-p[1])*(X-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1])
    z=np.minimum(np.minimum(edge(a,b),edge(b,c)),edge(c,a))
    if (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])<0:
        z=np.minimum(np.minimum(-edge(a,b),-edge(b,c)),-edge(c,a))
    return np.clip(.5+z/soft,0,1)
def portrait(j,t):
    bg=np.array([[.42,.49,.30],[.62,.56,.45],[.61,.64,.65],[.28,.28,.25]])[t%4]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=smoothnoise(8)[...,None]*rng.uniform(.04,.13)
    im+=smoothnoise(1.5)[...,None]*.018
    angle=rng.uniform(-.13,.13)
    scale=rng.uniform(.82,1.13)
    X=((xx-.5-rng.uniform(-.05,.05))*np.cos(angle)+(yy-.48)*np.sin(angle))/scale
    Y=(-(xx-.5)*np.sin(angle)+(yy-.48-rng.uniform(-.035,.035))*np.cos(angle))/scale
    cat=j in cats
    hw=rng.uniform(.235,.275) if cat else rng.uniform(.24,.29)
    hh=rng.uniform(.245,.285) if cat else rng.uniform(.265,.32)
    if j in [6,11,15]: hw*=.83
    if j in [1,9,12]: hw*=1.12
    fine=smoothnoise(.6); medium=smoothnoise(2); coarse=smoothnoise(7)
    fur=.022*fine+.025*medium+.025*coarse
    col=np.broadcast_to(base[j],(N,N,3)).copy()
    col*=rng.uniform(.84,1.13)
    col+=fur[...,None]
    # Fixed breed-associated coat patterns.
    if j in [0,3,7]:
        col-=np.exp(-(X/.05)**2)[...,None]*.06
        if j in [3,7]:
            spots=(smoothnoise(1.1)>1.05).astype(float)
            spots=gaussian_filter(spots,.45)
            col-=spots[...,None]*(.29 if j==3 else .25)
        stripes=np.sin(47*X+4*np.sin(Y*20))>.78
        col-=((Y<-.09)&(Y>-.21)&stripes)[...,None]*.12
    if j in [1,8]:
        patch=(coarse>rng.uniform(.3,.95)).astype(float)
        patch=gaussian_filter(patch,.8)
        if t%3!=0: col=col*(1-patch[...,None]*.65)
    if j==2:
        blaze=np.exp(-(X/(.035+.2*np.maximum(Y,0)))**2)
        col=col*(1-blaze[...,None])+np.array([.87,.84,.75])*blaze[...,None]
        col-=((Y<-.13)&(abs(X)>.1))[...,None]*.16
    if j==9:
        patch=np.clip((abs(X)-.075)/.025,0,1)
        col=col*(1-patch[...,None])+np.array([.09,.08,.07])*patch[...,None]
    if j==10:
        dark=.35*np.exp(-(X/.13)**2-((Y-.06)/.18)**2)
        col-=dark[...,None]
    if j==11:
        tan=np.exp(-((abs(X)-.09)/.06)**2-((Y+.07)/.055)**2)
        tan+=.8*np.exp(-(X/.10)**2-((Y-.12)/.11)**2)
        col+=np.minimum(tan,1)[...,None]*np.array([.38,.23,.09])
    if j==13:
        mask=np.exp(-((X/.19)**2+((Y+.025)/.20)**2))
        col=col*(1-.8*mask[...,None])+np.array([.20,.15,.11])*.8*mask[...,None]
    shade=.78+.25*np.sqrt(np.clip(1-(X/hw)**2-(Y/hh)**2,0,1))-.10*X/hw
    col*=shade[...,None]
    def paint(alpha,c):
        nonlocal im
        a=np.clip(alpha,0,1)[...,None]
        im=im*(1-a)+np.asarray(c)*a
    def ell(cx,cy,rx,ry,soft=.02,rough=0):
        d=1-((X-cx)/rx)**2-((Y-cy)/ry)**2+rough*medium
        return np.clip(.5+d/soft,0,1)
    # Shoulders behind the face.
    paint(ell(0,.39,hw*1.48,hh*1.25,rough=.045),col*.85)
    pointed=cat or j in [6,10,11,15]
    for s in [-1,1]:
        if pointed:
            a=(s*hw*.48,-hh*.57); b=(s*hw*1.01,-hh*.56); c=(s*hw*.86,-hh*(1.62 if j==6 else 1.40))
            ear=tri(X,Y,a,b,c)
            earcol=col*.80
            if j==13: earcol=np.array([.24,.17,.12])
            paint(ear,earcol)
            ai=(s*hw*.61,-hh*.68); bi=(s*hw*.88,-hh*.68); ci=(s*hw*.84,-hh*(1.44 if j==6 else 1.22))
            paint(tri(X,Y,ai,bi,ci),np.array([.43,.29,.27]) if cat or j==6 else col*.56)
        else:
            ear=ell(s*hw*.93,-hh*.08,hw*.43,hh*.89,rough=.05)
            ec=col*.65
            if j==2: ec=np.array([.36,.19,.08])+fur[...,None]
            if j==9: ec=np.array([.07,.065,.055])+fur[...,None]*.5
            paint(ear,ec)
    head=ell(0,0,hw,hh,rough=.025 if cat else .05)
    paint(head,col)
    # Paired muzzle lobes and nose.
    my=hh*(.38 if cat else .44)
    mr=hw*(.28 if cat else .37)
    muzzle=np.maximum(ell(-mr*.48,my,mr,hh*.29),ell(mr*.48,my,mr,hh*.29))
    mc=col*.93+.035
    if j in [0,2,3,7,9,13]: mc=col*.4+np.array([.48,.45,.39])
    if j==1: mc=col*.5+np.array([.40,.38,.34])
    if j in [10,12]: mc=col*.60
    paint(muzzle,mc)
    for s in [-1,1]:
        ex=s*hw*.44; ey=-hh*.12
        erx=hw*(.18 if cat else .20); ery=hh*(.115 if cat else .16)
        paint(ell(ex,ey,erx*1.13,ery*1.13),[.055,.045,.035])
        if cat:
            iris=np.array([.47,.53,.20]) if j not in [13,14] else np.array([.30,.52,.62])
            if j==4: iris=np.array([.63,.47,.12])
            paint(ell(ex,ey,erx*.91,ery*.87),iris)
            paint(ell(ex,ey,erx*.20,ery*.90),[.02,.025,.02])
        else:
            paint(ell(ex,ey,erx*.65,ery*.83),[.25,.16,.075])
            paint(ell(ex,ey,erx*.42,ery*.65),[.015,.012,.01])
        paint(ell(ex-erx*.21,ey-ery*.30,erx*.17,ery*.18),[.91,.91,.85])
    nr=hw*(.13 if cat else .21)
    ny=hh*.30
    paint(tri(X,Y,(-nr,ny),(nr,ny),(0,ny+hh*.17),soft=.006),
          [.27,.15,.13] if cat and j not in [4,5,14] else [.035,.027,.025])
    mouth=(np.abs(Y-(my+hh*.15))<.005)&(np.abs(X)<hw*.22)
    paint(mouth.astype(float)*.65,[.08,.065,.05])
    if cat:
        for s in [-1,1]:
            for dy in [-.025,0,.025]:
                line=np.abs(Y-(my+dy+s*(X-s*.10)*dy*4))<.0015
                line&=(s*X>.09)&(s*X<hw*1.25)
                paint(line.astype(float)*.38,[.78,.76,.67])
    im+=rng.normal(0,.008,im.shape)
    im=np.clip(im,0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im-.5)/.25).transpose(2,0,1).astype(np.float32)
portraits=np.stack([portrait(j,t) for t in range(32) for j in range(16)])
np.save("/work/portraits.npy",portraits)
for t in range(32): np.save(f"/work/portrait_{t:02d}.npy",portraits[t*16:(t+1)*16])
textures=[]
for t in range(128):
    sig=[0,.7,1.5,3,6,12,20,32][t%8]
    a=rng.normal(size=(64,64,3))
    for c in range(3):
        a[:,:,c]=gaussian_filter(a[:,:,c],sig)
    a/=a.std()+1e-8
    a=.65*a+.35*a.mean(2,keepdims=True)
    a*= [.25,.5,1,1.5][(t//8)%4]
    a+=rng.uniform(-.7,.7,size=(1,1,3))
    textures.append(np.clip(a,-2,2).transpose(2,0,1))
textures=np.asarray(textures,dtype=np.float32)
for t in range(8): np.save(f"/work/texture_{t:02d}.npy",textures[t*16:(t+1)*16])
print("Created",portraits.shape,"portrait inputs and",textures.shape,"texture inputs.")
