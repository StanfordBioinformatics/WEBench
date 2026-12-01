
import numpy as np
from scipy.ndimage import gaussian_filter,zoom
N=128
Y,X=np.mgrid[0:N,0:N]
def rot(a,b=0):
    cy,sy=np.cos(a),np.sin(a);cx,sx=np.cos(b),np.sin(b)
    return np.array([[cy,sy*sx,sy*cx],[0,cx,-sx],[-sy,cy*sx,cy*cx]])
def render(j,v,color=0,pattern=0):
    rng=np.random.default_rng(768162+v*981)
    cat=j in [0,3,5,6]
    close=(v//4)%2==0
    scale=1.40 if close else 2.05
    px=(X/(N-1)-.5)*scale
    py=(.5-Y/(N-1))*scale+(-.04 if close else -.26)
    yaw=[-.42,-.12,.18,.48][v%4]+rng.uniform(-.1,.1)
    R=rot(yaw,rng.uniform(-.1,.12))
    light=np.array([rng.choice([-1,1])*.45,.7,1.1]);light/=np.linalg.norm(light)
    zz=np.full((N,N),-10.)
    typ=np.zeros((N,N),int)
    pos=np.zeros((N,N,3))
    nor=np.zeros_like(pos)
    loc=np.zeros_like(pos)
    ids=np.zeros((N,N),int)
    objects=[]
    def add(c,r,t=1,rotation=None):
        objects.append((np.array(c),np.array(r),t,np.eye(3) if rotation is None else rotation))
    def triangle(a,b,c,t):
        # Triangle vertices in animal coordinates, projected orthographically.
        a,b,c=[R@np.array(q) for q in (a,b,c)]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-7:return
        u=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))/den
        w=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))/den
        s=1-u-w
        z=u*a[2]+w*b[2]+s*c[2]
        mask=(u>=0)&(w>=0)&(s>=0)&(z>zz)
        nn=np.cross(b-a,c-a);nn/=np.linalg.norm(nn)
        if nn[2]<0:nn=-nn
        pp=np.stack([px,py,z],-1)@R
        zz[mask]=z[mask];typ[mask]=t;pos[mask]=pp[mask];nor[mask]=nn;loc[mask]=0
    # Sitting body and forelegs, partly cropped in portraits.
    add([0,-.63,-.18],[.39 if cat else .48,.59,.29])
    add([0,-.31,-.04],[.28 if cat else .34,.35,.24])
    for side in [-1,1]:
        add([side*(.17 if cat else .24),-.92,.03],[.085 if cat else .12,.31,.11])
        add([side*(.17 if cat else .24),-1.19,.12],[.11 if cat else .15,.07,.18])
    if cat:
        rx=.325 if j!=6 else .35
        ry=.305 if j!=6 else .385
        if j==6:
            add([0,-.32,-.06],[.41,.38,.28])
            add([0,-.055,.22],[.085,.13,.075])
        add([0,0,0],[rx,ry,.245])
        if j==6:
            add([-.085,-.16,.26],[.115,.085,.095],2)
            add([.085,-.16,.26],[.115,.085,.095],2)
            add([0,-.235,.24],[.11,.05,.08],2)
            add([0,-.115,.36],[.047,.025,.025],4)
        else:
            add([-.078,-.12,.218],[.10,.071,.083],2)
            add([.078,-.12,.218],[.10,.071,.083],2)
            add([0,-.19,.17],[.085,.045,.08],2)
            add([0,-.09,.308],[.042,.022,.021],4)
        for s in [-1,1]:
            add([s*.135,.057,.212],[.068,.046,.039],5)
            add([s*.135,.057,.238],[.052,.034,.016],6)
    else:
        rx={1:.37,2:.335,4:.32,7:.355}[j]
        ry={1:.32,2:.32,4:.35,7:.29}[j]
        add([0,0,0],[rx,ry,.24])
        for s in [-1,1]:
            add([s*.20,-.02,.10],[.17,.19,.16])
        mz={1:.29,2:.35,4:.28,7:.30}[j]
        add([0,-.21,mz-.05],[.16,.074,.075],7)
        for s in [-1,1]:
            add([s*.078,-.12,mz-.04],[.12,.095,.11],2)
        add([0,-.065,mz+.06],[.086,.052,.044],4)
        add([0,-.235,mz-.07],[.13,.053,.06],2)
        if v%3==1:
            add([0,-.275,mz-.005],[.071,.083,.026],8)
        for s in [-1,1]:
            add([s*.163,.075,.192],[.064,.048,.04],5)
            add([s*.163,.075,.218],[.039,.031,.020],6)
            if j in (1,4) or v%3==2:
                ang=s*.30
                RR=np.array([[np.cos(ang),-np.sin(ang),0],[np.sin(ang),np.cos(ang),0],[0,0,1]])
                add([s*.315,.125,.005],[.095,.20,.055],9,RR)
    # Intersect every ellipsoid and retain its nearest surface.
    for k,(c,r,t,O) in enumerate(objects):
        Q=R@O;cc=R@c
        A=Q@np.diag(1/r**2)@Q.T
        dx=px-cc[0];dy=py-cc[1]
        aa=A[2,2];bb=2*(A[2,0]*dx+A[2,1]*dy)
        dd=A[0,0]*dx**2+2*A[0,1]*dx*dy+A[1,1]*dy**2-1
        disc=bb*bb-4*aa*dd
        z=(-bb+np.sqrt(np.maximum(disc,0)))/(2*aa)+cc[2]
        mask=(disc>=0)&(z>zz)
        xyz=np.stack([px,py,z],-1)
        lc=(xyz-cc)@Q
        nn=(lc/r**2)@Q.T
        nn/=np.maximum(np.linalg.norm(nn,axis=-1,keepdims=True),1e-8)
        pp=xyz@R
        zz[mask]=z[mask];typ[mask]=t;pos[mask]=pp[mask];nor[mask]=nn[mask]
        loc[mask]=(lc/r)[mask];ids[mask]=k+1
    # Ears: external fur and slightly inset pink inner surfaces.
    if cat:
        for s in [-1,1]:
            triangle([s*.11,.21,.055],[s*.34,.19,.00],[s*.285,.66 if j==6 else .49,-.025],1)
            triangle([s*.155,.255,.061],[s*.30,.235,.02],[s*.277,.51,.002],3)
    elif j in (2,7) and v%3!=2:
        for s in [-1,1]:
            triangle([s*.20,.20,.04],[s*.39,.16,.00],[s*.32,.42,-.05],1)
            triangle([s*.245,.23,.047],[s*.35,.205,.01],[s*.315,.355,-.022],3)
    # Continuous pigmentation and low-amplitude fur microtexture.
    x,y,z=np.moveaxis(pos,-1,0)
    coarse=np.zeros((N,N));fine=np.zeros((N,N))
    for k in range(8):
        d=rng.normal(size=3);d/=np.linalg.norm(d)
        arg=x*d[0]+y*d[1]+z*d[2]
        coarse+=np.sin(arg*rng.uniform(8,22)+rng.uniform(0,6.28))/5
        fine+=np.sin(arg*rng.uniform(160,330)+rng.uniform(0,6.28))/6
    palettes={
      0:[[.64,.38,.18],[.73,.48,.28],[.56,.36,.22],[.68,.43,.23]],
      3:[[.72,.53,.29],[.64,.50,.33],[.76,.61,.39],[.64,.58,.44]],
      5:[[.67,.67,.63],[.53,.55,.53],[.71,.70,.65],[.61,.56,.45]],
      6:[[.49,.42,.32],[.59,.56,.49],[.37,.35,.31],[.66,.48,.29]],
      1:[[.89,.87,.81],[.92,.90,.86],[.84,.82,.77],[.90,.86,.78]],
      2:[[.61,.40,.25],[.47,.49,.49],[.73,.56,.39],[.45,.32,.23]],
      4:[[.66,.41,.21],[.58,.36,.22],[.67,.45,.29],[.49,.33,.23]],
      7:[[.13,.13,.12],[.32,.35,.37],[.28,.24,.19],[.41,.29,.19]]}
    base=np.array([[.72,.53,.31],[.55,.46,.35],[.64,.64,.60],[.39,.35,.30]][color])*rng.uniform(.92,1.08)
    col=np.broadcast_to(base,(N,N,3)).copy()
    if pattern==0:
        spacing=.14
        dark=np.zeros((N,N))
        for sy in np.arange(-1.3,.7,spacing*1.15):
            for sx in np.arange(-.6,.7,spacing*1.3):
                cx=sx+rng.uniform(-.03,.03);cy=sy+rng.uniform(-.03,.03)
                rr=spacing*rng.uniform(.19,.34)
                d=np.sqrt(((x-cx+.025*np.sin(z*18))/rr)**2+((y-cy)/(rr*rng.uniform(.8,1.4)))**2)
                spot=np.exp(-((d-.8)/.34)**2)
                if pattern==0:spot*=.65+.35*np.sin(np.arctan2(y-cy,x-cx)*3+coarse*2)**2
                dark=np.maximum(dark,spot)
        col*=1-.66*dark[...,None]
    if pattern==1:
        stripe=np.maximum(np.cos(x*44+3*np.sin(y*17)+coarse*2),0)**4
        col*=1-.36*stripe[...,None]
    if j==6:
        ruff=(y<-.16)&(y>-.61)&(z>.02)
        col[ruff]=.60*col[ruff]+.40*np.array([.72,.68,.59])
    if j==0:col*=1-.13*np.exp(-(x/.20)**2)[...,None]
    if j==1:
        patch=((x-(.20 if v%2 else -.20))/.19)**2+((y-.10)/.24)**2<1+.12*coarse
        if v%4!=2:col[patch]=np.array([.38,.26,.16]) if v%4!=1 else [.13,.12,.10]
    if j in (1,2,4,7):
        white=(np.abs(x)<(.14+.05*np.cos(9*y)))&(y<-.26)&(z>-.1)
        if j==1 or v%4!=2:col[white]=np.array([.86,.84,.78])
        if j==2 and v%4 in (0,2):
            blaze=(np.abs(x)<.035+.015*np.cos(y*10))&(y>-.19)&(z>.15)
            col[blaze]=[.85,.83,.77]
        if j in (4,7) and v%4 in (2,3):
            brindle=np.maximum(np.sin(85*x+13*y+4*coarse),0)**4
            col*=1-.45*brindle[...,None]
        if j==4:
            mask=np.exp(-((x/.19)**2+((y+.11)/.20)**2))*(z>.15)
            col*=1-.80*mask[...,None]
    col*=1+.035*fine[...,None]+.035*coarse[...,None]
    # Material assignments.
    m=typ==2
    if cat:
        pale=np.array([.73,.68,.57]) if j!=5 else np.array([.76,.75,.69])
        col[m]=.45*col[m]+.55*pale
    else:
        if j==1 or (j==2 and v%4 in (0,2)):col[m]=[.79,.76,.69]
        elif j==4:col[m]*=.25
        else:col[m]*=.70
    col[typ==3]=[.49,.34,.31]
    col[typ==4]=[.27,.15,.14] if cat else [.045,.041,.037]
    col[typ==5]=[.055,.046,.034]
    col[typ==7]=[.055,.038,.035]
    col[typ==8]=[.62,.32,.35]
    col[typ==9]*=.72
    # Iris and pupil texture in local eye coordinates.
    eye=typ==6
    u,w=loc[...,0],loc[...,1]
    r=np.sqrt(u*u+w*w)
    ec=np.array([.51,.57,.28]) if cat else np.array([.25,.15,.066])
    iris=ec[None,None,:]*(.85+.15*np.sin(np.arctan2(w,u)*37+r*19))[...,None]
    col[eye]=iris[eye]
    pupil=(u*u/(.16 if cat else .48)**2+w*w/(.88 if cat else .48)**2)<1
    col[eye&pupil]=[.012,.014,.011]
    # Diffuse + material-specific specular reflection.
    diffuse=np.maximum(0,nor@light)
    shade=.38+.63*diffuse
    img=col*shade[...,None]
    halfv=light+np.array([0,0,1]);halfv/=np.linalg.norm(halfv)
    gloss=(typ==6)|(typ==4)|(typ==8)
    spec=np.maximum(nor@halfv,0)**36
    img+=gloss[...,None]*spec[...,None]*.5
    # Independent softly textured environment.
    b=gaussian_filter(rng.normal(size=(N,N)),9);b/=b.std()
    if v%3==0:bc=np.array([.38,.44,.27])
    elif v%3==1:bc=np.array([.56,.51,.44])
    else:bc=np.array([.45,.48,.51])
    bg=bc[None,None,:]+.07*b[...,None]+.04*(Y/N)[...,None]
    img[typ==0]=bg[typ==0]
    # Screen-projected fur fibers; longer at the Maine Coon's ruff and silhouette.
    fur=np.isin(typ,[1,2,9])
    candidates=np.flatnonzero(fur.ravel())
    count=13000 if j==6 else 9000
    chosen=rng.choice(candidates,count)
    sy,sx=np.unravel_index(chosen,(N,N))
    p=pos[sy,sx]
    vx=p[:,0]*1.8
    vy=-.7+np.maximum(p[:,1],0)*2.7
    dr=np.stack([vx,vy,np.zeros(count)],1)@R.T
    dx=dr[:,0];dy=-dr[:,1]
    norm=np.sqrt(dx*dx+dy*dy)+1e-8
    dx/=norm;dy/=norm
    angle=rng.normal(0,.28,count)
    dx,dy=dx*np.cos(angle)-dy*np.sin(angle),dx*np.sin(angle)+dy*np.cos(angle)
    length=rng.uniform(5.0,11.0,count) if j==6 else rng.uniform(.25,1.0,count)
    if not close:length*=.75
    haircol=img[sy,sx]*(1+rng.normal(0,.12,count)[:,None])
    acc=np.zeros((N*N,3));mass=np.zeros(N*N)
    for t in np.linspace(0,1,7):
        fx=sx+dx*length*t;fy=sy+dy*length*t
        ix=np.floor(fx).astype(int);iy=np.floor(fy).astype(int)
        for ox,oy in [(0,0),(1,0),(0,1),(1,1)]:
            ax=ix+ox;ay=iy+oy
            good=(ax>=0)&(ax<N)&(ay>=0)&(ay<N)
            ww=(1-np.abs(fx-ax))*(1-np.abs(fy-ay))*.15
            flat=ay[good]*N+ax[good]
            np.add.at(acc,flat,haircol[good]*ww[good,None])
            np.add.at(mass,flat,ww[good])
    acc=acc.reshape(N,N,3);mass=mass.reshape(N,N,1)
    img=(img+acc)/(1+mass)
    # Fixed, thin projected whiskers on both morphologies.
    for side in [-1,1]:
        for k in range(5):
            a=np.array([side*.08,-.14-k*.012,.36 if j==6 else .30])
            b=np.array([side*(.45+.025*k)*(1.15 if j==6 else 1),-.08-.065*k,.33])
            c=(a+b)/2+np.array([0,.02,0])
            for t in np.linspace(0,1,70):
                q=R@((1-t)**2*a+2*t*(1-t)*c+t*t*b)
                fx=(q[0]/scale+.5)*(N-1)
                fy=(.5-(q[1]+(.04 if close else .26))/scale)*(N-1)
                ix=int(round(fx));iy=int(round(fy))
                if 0<=ix<N and 0<=iy<N:
                    img[iy,ix]=.68*img[iy,ix]+.32*np.array([.81,.79,.71])
    img=gaussian_filter(np.clip(img,0,1),[.35,.35,0])
    img=zoom(img,(.5,.5,1),order=1)
    img=np.clip(img*rng.uniform(.90,1.10)+rng.uniform(-.025,.025),0,1)
    return ((img.transpose(2,0,1)-.5)/.25).astype(np.float32)
def build():
    metadata=[]
    for batch in range(8):
        a=[];m=[]
        for v in [batch*2,batch*2+1]:
            for j in range(8):
                a.append(render(j,v));m.append([2,v,j])
        np.save(f"/work/three_d_{batch:02d}.npy",np.stack(a));metadata.append(m)
    np.save("/work/three_d_metadata.npy",np.array(metadata))
if __name__=="__main__":build()
