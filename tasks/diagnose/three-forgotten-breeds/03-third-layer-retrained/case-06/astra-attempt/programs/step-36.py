# WHY: Generate a fixed full-body/side-view probe bank from geometric shapes and procedural textures only.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
coats=np.array([[.81,.76,.64],[.57,.33,.16],[.37,.40,.43],[.66,.47,.29],
 [.63,.40,.20],[.78,.76,.70],[.44,.43,.40],[.58,.39,.18],
 [.11,.10,.09],[.10,.11,.11],[.79,.51,.23],[.72,.62,.43],
 [.37,.40,.43],[.87,.86,.80],[.65,.53,.47],[.73,.60,.37]])
cats={0,2,12,14}; fluffy={0,4,6,7,9,10,13,15}
N=128
y,x=np.mgrid[:N,:N]
def img(j,rep):
    r=np.random.default_rng(995000+100*j+rep)
    # All stochastic choices are fixed by these seeds, independently of network responses.
    X=(x-64-r.uniform(-7,7))/r.uniform(.9,1.12)
    Y=(y-65-r.uniform(-6,6))/r.uniform(.9,1.1)
    bg=np.array([[.29,.36,.19],[.55,.48,.37],[.47,.53,.56],[.72,.70,.65]][rep%4])
    im=np.broadcast_to(bg,(N,N,3)).copy()
    for c in range(3):
        a=gaussian_filter(r.normal(size=(N,N)),4)
        a/=a.std()
        im[:,:,c]+=.06*a
    common=gaussian_filter(r.normal(size=(N,N)),.7);common/=common.std()
    coarse=gaussian_filter(r.normal(size=(N,N)),2.4);coarse/=coarse.std()
    coat=coats[j]*r.uniform(.8,1.15)
    side=rep>=8
    hx=-23 if side else 0
    hy=-20 if side else -28
    if side:
        bw,bh=36,21
    else:
        bw,bh=24,35
    def ell(cx,cy,rx,ry,rot=0,soft=1.2):
        u=(X-cx)*np.cos(rot)+(Y-cy)*np.sin(rot)
        v=-(X-cx)*np.sin(rot)+(Y-cy)*np.cos(rot)
        rho=np.sqrt((u/rx)**2+(v/ry)**2)
        edge=(.12*common if j in fluffy else .025*common)
        return np.clip((1-rho)*min(rx,ry)/soft+.5+edge,0,1)
    body=ell(5 if side else 0,8,bw,bh,soft=1.5)
    legs=np.zeros((N,N))
    if side:
        for lx in [-19,-9,23,31]:
            legs=np.maximum(legs,ell(lx,32,5.5,23,rot=r.uniform(-.12,.12)))
    else:
        for lx in [-13,13]:
            legs=np.maximum(legs,ell(lx,32,7,25))
    tail=np.zeros((N,N))
    if j in {0,2,12,14}:
        tail=np.maximum(ell(29,22,9,22,rot=-.6),ell(38,6,6,15,rot=.1))
    elif j in {6,10,13}:
        tail=np.maximum(ell(29,-9,17,12),ell(41,0,9,13))
    else:
        tail=ell(37,7,19,5,rot=-.55)
    neck=ell(hx+4,hy+15,21 if j in fluffy else 14,22)
    hw=20 if j in cats else (21 if j in {6,10,11,13} else 17)
    hh=19 if j in cats or j==11 else 22
    head=ell(hx,hy,hw,hh,soft=1.4)
    ears=np.zeros((N,N))
    upright=j in cats or j in {3,6,8,10,13}
    for s in [-1,1]:
        if upright:
            ex=hx+s*(hw*.68)
            # Pointed triangles, softened at the boundaries.
            ymin=hy-hh-18
            widening=np.maximum(0,(Y-ymin)*.42)
            m=np.clip(np.minimum((Y-ymin),hy+2-Y),0,1)*np.clip((widening-np.abs(X-ex))/1.2,0,1)
        else:
            m=ell(hx+s*(hw*.95),hy+3,8,23 if j in {4,15} else 16,rot=s*.13)
        ears=np.maximum(ears,m)
    mask=np.maximum.reduce([tail,legs,body,neck,ears,head])
    # Fur/clump texture follows radial head flow, with independent body flow.
    ang=np.arctan2(Y-hy,X-hx)
    rad=np.hypot(Y-hy,X-hx)
    t=r.normal(size=(256,256));t=gaussian_filter(t,(5,.6));t/=t.std()
    hair=map_coordinates(t,[rad*2,(ang+np.pi)*35],order=1,mode='wrap')
    amp=.16 if j in fluffy else .07
    if j==14: amp=.025
    shade=.92+.13*np.exp(-((X+13)**2+(Y+20)**2)/1500)-.15*(X/65)
    surface=coat[None,None,:]*(shade+amp*hair+.05*coarse+.018*common)[:,:,None]
    def pigment(m,col):
        nonlocal surface
        m=np.clip(m,0,1)[:,:,None]
        surface=surface*(1-m)+np.asarray(col)*m
    face=ell(hx,hy+1,hw*.85,hh*.85,soft=3)
    if j==0:
        pigment(face*.85,coat*.24+(.018*common)[:,:,None])
        pigment(ears*.8,coat*.30)
        pigment(legs*np.clip((Y-36)/8,0,1),coat*.33)
    if j in {1,7,11}:
        pigment(ell(hx,hy+10,hw*.70,hh*.55,soft=3),coat*.20+.015)
    if j==1:
        pigment(ell(hx+3,hy+32,8,15),np.array([.80,.77,.69]))
    if j==5:
        mark=(coarse>.3).astype(float)*body
        pigment(mark*.85,np.array([.28,.17,.10]))
        pigment(ears,np.array([.25,.15,.09]))
        pigment(head*np.clip((hx-X+4)/9,0,1),np.array([.27,.17,.10]))
    if j==6:
        mantle=body*np.clip((18-Y)/20,0,1)
        pigment(mantle*.6,np.array([.17,.18,.18])+.05*hair[:,:,None])
        pigment(face*.5,np.array([.21,.21,.19])+.04*hair[:,:,None])
        pigment(neck*np.clip((Y-hy-8)/20,0,1)*.45,np.array([.70,.68,.61])+.05*hair[:,:,None])
    if j==8:
        pigment(legs*np.clip((Y-15)/14,0,1)*.9,np.array([.51,.29,.12]))
        pigment(ell(hx,hy+9,10,9),np.array([.48,.27,.11]))
    if j==15:
        surface+=.05*coarse[:,:,None]
    im=im*(1-mask[:,:,None])+np.clip(surface,0,1)*mask[:,:,None]
    def paint(m,col):
        nonlocal im
        im=im*(1-m[:,:,None])+np.asarray(col)*m[:,:,None]
    # Facial geometry is small relative to the whole-body composition.
    eyes=[-1,1] if not side else [-1]
    for s in eyes:
        ex=hx+s*7.8;ey=hy-2
        paint(ell(ex,ey,3.0,2.3,soft=.6),np.array([.045,.037,.03]))
        ec=np.array([.24,.17,.07])
        if j==0:ec=np.array([.21,.42,.65])
        if j==2:ec=np.array([.63,.39,.10])
        if j==12:ec=np.array([.25,.41,.20])
        paint(ell(ex,ey,1.7,1.7,soft=.4),ec)
        paint(ell(ex,ey,.7,1.4,soft=.3),np.array([.01,.01,.01]))
        paint(ell(ex-.8,ey-.7,.6,.5,soft=.2),np.array([.8,.8,.78]))
    nx=hx-12 if side else hx
    ny=hy+8
    paint(ell(nx,ny,3.8 if j in cats else 5,2.4,soft=.6),np.array([.055,.043,.038]))
    paint(ell(nx,ny+3,.6,2.6,soft=.4),np.array([.12,.09,.07]))
    if j==6:
        for s in eyes:
            ring=np.exp(-((np.hypot((X-hx-s*7.8)/1.3,Y-hy+2)-4.5)/.9)**2)*.6
            paint(ring,np.array([.67,.65,.58]))
    im=gaussian_filter(im,(.6,.6,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if rep%2: im=im[:,::-1]
    im*=r.uniform(.9,1.1)
    return np.transpose((np.clip(im,0,1)-.5)/.25,(2,0,1)).astype(np.float32)
B=np.array([img(j,rep) for rep in range(16) for j in range(16)])
np.save('/work/body.npy',B)
for b in range(16):np.save(f'/work/body_{b:02d}.npy',B[16*b:16*(b+1)])
print('Saved full-body bank',B.shape)
