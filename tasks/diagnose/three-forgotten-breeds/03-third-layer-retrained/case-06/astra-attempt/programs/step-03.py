# WHY: Construct a predetermined synthetic probe bank; this code does not run any network.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
rng=np.random.default_rng(51037)
N=64
yy,xx=np.mgrid[:N,:N]
names=['Birman','Boxer','British Shorthair','Chihuahua','English Cocker Spaniel','German Shorthaired Pointer','Keeshond','Leonberger','Miniature Pinscher','Newfoundland','Pomeranian','Pug','Russian Blue','Samoyed','Sphynx','Wheaten Terrier']
# Colours are approximate RGB appearance descriptions, not measurements.
coats=np.array([[.81,.76,.64],[.57,.33,.16],[.37,.40,.43],[.66,.47,.29],
 [.63,.40,.20],[.78,.76,.70],[.44,.43,.40],[.58,.39,.18],
 [.11,.10,.09],[.10,.11,.11],[.79,.51,.23],[.72,.62,.43],
 [.37,.40,.43],[.87,.86,.80],[.65,.53,.47],[.73,.60,.37]])
cats={0,2,12,14}; fluffy={0,4,6,7,9,10,13,15}
def field(r,scale):
    z=gaussian_filter(r.normal(size=(64,64)),scale,mode='reflect')
    return z/(z.std()+1e-8)
def portrait(j,rep):
    r=np.random.default_rng(30000+1000*j+rep)
    X=(xx-32-r.uniform(-4,4))/r.uniform(.88,1.12)
    Y=(yy-31-r.uniform(-3,3))/r.uniform(.90,1.12)
    # Background: softly textured vegetation, wall, or earth.
    bg=[np.array([.32,.39,.23]),np.array([.60,.54,.46]),np.array([.40,.46,.48])][rep%3]
    im=np.broadcast_to(bg,(64,64,3)).copy()
    for c in range(3):
        im[:,:,c]+=.08*field(r,4)+.025*field(r,.7)
    fur=field(r,.6)*.018+field(r,2)*.025
    edge=field(r,.8)*(0.5 if j in fluffy else .12)
    head_w=15.2 if j in cats else (15.0 if j in {6,10,11,13} else 13.2)
    head_h=15.5 if j in cats else (14.4 if j in {1,11} else 17.0)
    coat=coats[j]*r.uniform(.85,1.12)
    shade=.90+.12*np.exp(-((X+5)**2+(Y+6)**2)/150)-.12*X/30
    col=np.clip(coat[None,None,:]*shade[:,:,None]+fur[:,:,None],0,1)
    def paint(mask,color):
        nonlocal im
        if np.ndim(color)==1: color=np.broadcast_to(color,im.shape)
        m=np.clip(mask,0,1)[:,:,None]
        im=im*(1-m)+color*m
    def ell(cx,cy,rx,ry,soft=.8,angle=0):
        u=(X-cx)*np.cos(angle)+(Y-cy)*np.sin(angle)
        v=-(X-cx)*np.sin(angle)+(Y-cy)*np.cos(angle)
        return np.clip((1-(u/rx)**2-(v/ry)**2)*min(rx,ry)/soft+.5,0,1)
    paint(ell(0,28,23,24,1.5),col*.89)
    # Ears, before the head.
    upright=j in cats or j in {3,6,8,10,13}
    if upright:
        for sign in [-1,1]:
            ec=sign*(11 if j in cats else 12)
            w=np.maximum(0,(Y+29)/2.7+1)
            m=np.clip(np.minimum((Y+29)/.9,(-Y-5)/.9),0,1)*np.clip((w-np.abs(X-ec-sign*(-Y-13)*.13))/.8,0,1)
            paint(m,col*.83)
            inner=m*ell(ec,-16,3.7,8,1)
            paint(inner,np.clip(coat*.55+np.array([.12,.04,.035]),0,1))
    else:
        for sign in [-1,1]:
            eh=18 if j in {4,15} else 13
            paint(ell(sign*14,-1,7,eh,1.1,sign*.15),col*(.68 if j in {4,5,7} else .83))
    head=np.clip((1-(X/head_w)**2-(Y/head_h)**2)*head_w+.5+edge,0,1)
    paint(head,col)
    # Face masks and coat markings.
    if j==0:
        paint(ell(0,1,11.8,12,2)*head,col*.39)
    if j in {1,7,11}:
        paint(ell(0,7,10,9,2)*head,col*.22+.018)
    if j==6:
        paint(ell(0,-3,10,12,2)*head,col*.58)
    if j==5:
        spots=field(r,.9)>r.uniform(.4,.9)
        paint(head*spots*.7,np.array([.27,.17,.11]))
        paint(ell(-7,-4,9,12,1)*head,np.array([.29,.19,.13]))
    if j==8:
        tan=np.array([.52,.30,.13])
        for sign in [-1,1]:
            paint(ell(sign*7,-6,3.0,1.8,1),tan)
            paint(ell(sign*5,8,4,5,1),tan)
    muzzle_col=coat*(1.10 if j not in {0,1,7,11} else .32)
    muzzle_col=np.clip(muzzle_col,0,1)
    if j in {2,12,14}: muzzle_col=coat*1.12
    muzzle_y=6 if j in cats or j==11 else 8
    paint(ell(0,muzzle_y,8,5.5,1.4),muzzle_col+fur[:,:,None])
    if j==1: paint(ell(0,12,6,3,1),np.array([.78,.75,.67]))
    # Eyes and glints.
    ey=-4 if j in cats else -3
    ec=np.array([.15,.20,.12])
    if j==0: ec=np.array([.22,.42,.63])
    if j==2: ec=np.array([.59,.38,.10])
    if j==12: ec=np.array([.30,.43,.23])
    for sign in [-1,1]:
        paint(ell(sign*6.2,ey,3,2.4,.4),np.array([.055,.045,.035]))
        paint(ell(sign*6.2,ey,1.8,1.8,.3),ec)
        paint(ell(sign*6.2,ey,.65,1.6,.25),np.array([.018,.018,.015]))
        paint(ell(sign*6.2-.6,ey-.7,.55,.5,.2),np.array([.78,.80,.78]))
    ny=5 if j in cats else (6 if j==11 else 9)
    paint(ell(0,ny,2.7 if j in cats else 3.9,1.6 if j in cats else 2.6,.5),np.array([.075,.060,.055]))
    paint(ell(0,ny-.7,1.2,.45,.3),np.array([.25,.23,.22]))
    paint(ell(0,ny+3,.35,2,.3),np.array([.12,.10,.09]))
    # Fine coat texture, camera softness, exposure, and colour cast.
    im+=r.normal(0,.012,(64,64,1))
    im=gaussian_filter(im,(r.uniform(.25,.65),r.uniform(.25,.65),0))
    im=im*r.uniform(.85,1.15)+r.uniform(-.035,.035,(1,1,3))
    if rep%2: im=im[:,::-1]
    return np.transpose((np.clip(im,0,1)-.5)/.25,(2,0,1)).astype(np.float32)
portraits=np.array([portrait(j,rep) for rep in range(16) for j in range(16)])
np.save('/work/portraits.npy',portraits)
textures=[]
meta=[]
for k in range(256):
    r=np.random.default_rng(85000+k)
    scale=[.4,1,2,4,8,12,18,25][k%8]
    base=coats[(k//8)%16]
    im=np.empty((64,64,3))
    common=field(r,scale)
    detail=field(r,.65)
    for c in range(3):
        im[:,:,c]=base[c]+.18*common+.035*detail+.06*field(r,scale)
    if k>=128:
        # A softly shaded foreground ellipsoid over a contrasting background.
        X=(xx-32)/r.uniform(16,26); Y=(yy-35)/r.uniform(20,31)
        m=np.clip((1-X*X-Y*Y)*3+.5,0,1)
        bg=r.uniform(.15,.65,3)+.08*field(r,5)[:,:,None]
        im=im*m[:,:,None]+bg*(1-m[:,:,None])
    textures.append(np.transpose((np.clip(im,0,1)-.5)/.25,(2,0,1)))
    meta.append((scale,int((k//8)%16),int(k>=128)))
np.save('/work/textures.npy',np.array(textures,dtype=np.float32))
np.save('/work/texture_meta.npy',np.array(meta))
np.save('/work/probe.npy',portraits[:16])
print('Saved',portraits.shape,'and',len(textures),'textures.')
D=np.load('/work/weights.npz')
for j in range(16):
    print(j,names[j], 'fc2 norm/bias',np.round([np.linalg.norm(D['fc2_w'][j]),D['fc2_b'][j]],4))
