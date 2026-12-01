# WHY: Build a fixed, non-adaptive set of synthetic diagnostic inputs; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(82619)
H=96
Y,X=np.mgrid[-1:1:complex(H),-1:1:complex(H)]
def field(r,scale):
    a=gaussian_filter(r.normal(size=(H,H)),scale)
    return a/(a.std()+1e-8)
def ellipse(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2
def blend(im,col,m):
    return im*(1-m[...,None])+np.asarray(col)*m[...,None]
def portrait(j,seed):
    r=np.random.default_rng(26000+seed)
    angle=r.uniform(-.2,.2); sc=r.uniform(.78,1.2)
    x=(X*np.cos(angle)+Y*np.sin(angle)-r.uniform(-.14,.14))/sc
    y=(-X*np.sin(angle)+Y*np.cos(angle)-r.uniform(-.12,.12))/sc
    n0=field(r,9); n1=field(r,2.2); n2=field(r,.6); nf=field(r,.25)
    bg=np.array([[.24,.34,.18],[.48,.43,.32],[.46,.54,.59],[.68,.65,.58]])[seed%4]
    im=np.clip(bg+n0[...,None]*.12+n1[...,None]*.018,0,1)
    cat=j in [0,3,4,5,6,10,11,13]
    pointed=j in [4,13]
    black=j in [5,15]
    white=j in [11,14]
    colors={0:[.58,.34,.15],1:[.82,.77,.67],2:[.62,.38,.16],3:[.70,.47,.22],
            4:[.76,.67,.51],5:[.075,.065,.06],6:[.52,.51,.45],7:[.40,.23,.10],
            8:[.70,.67,.60],9:[.67,.59,.45],10:[.40,.36,.29],11:[.80,.75,.66],
            12:[.63,.50,.32],13:[.78,.76,.69],14:[.83,.84,.80],15:[.10,.105,.10]}
    base=np.array(colors[j])*r.uniform(.8,1.12)
    fur=np.ones((H,H,3))*base
    fur+= (n1*.025+n2*.025+nf*.012)[...,None]
    if j in [0,3,6,10]:
        if j==0:
            pat=np.clip(n2,0,2)*.055
        elif j in [3,6]:
            spots=(n1>r.uniform(.4,.9)).astype(float)
            if j==3:
                ring=np.clip((n1-.45)*4,0,1)*np.clip((1.6-n1)*3,0,1)
                pat=ring*.30
            else: pat=gaussian_filter(spots,.45)*.29
        else:
            pat=np.maximum(np.sin(24*x+6*np.sin(5*y)+n1),0)*.18
        fur-=pat[...,None]
    if j in [1,2,7,8,9]:
        patches=1/(1+np.exp(-5*(n0+n1*.2-r.uniform(-.25,.5))))
        dark=np.array([.19,.12,.075]) if j!=9 else np.array([.32,.28,.24])
        if j==2: dark=np.array([.08,.075,.07])
        fur=fur*(1-patches[...,None]*.8)+dark*patches[...,None]*.8
    if j==8:
        speck=(n2>1.0).astype(float)
        fur-=gaussian_filter(speck,.3)[...,None]*.24
    if pointed:
        face=1/(1+np.exp(10*(ellipse(x,y,0,.04,.46,.46)-1)))
        fur=blend(fur,[.25,.20,.16] if j==4 else [.32,.33,.32],face*.85)
        if j==13:
            wedge=np.clip((.24+.65*y-np.abs(x))*16,0,1)
            fur=blend(fur,[.86,.84,.77],wedge)
    if j==12:
        muzzle=1/(1+np.exp(np.clip(12*(ellipse(x,y,0,.20,.38,.25)-1),-60,60)))
        fur=blend(fur,[.12,.105,.085],muzzle)
    # Soft, irregular outlines, with a chest beneath the head.
    hw=.52 if cat else (.60 if j in [1,12,14] else .49)
    hh=.48 if cat else (.47 if j in [1,12] else .56)
    if j==11: hw=.58
    if j==10: hh=.56
    dist=ellipse(x,y,0,-.03,hw,hh)
    edge_noise=n2*(.035 if j in [9,10,11,14,15] else .012)
    head=np.clip((1-dist+edge_noise)*18+.5,0,1)
    chest=np.clip((1-ellipse(x,y,0,.82,.61,.67)+edge_noise)*12+.5,0,1)
    bodyfur=fur*.86
    im=blend(im,bodyfur,chest)
    # Ears behind the face.
    upright=cat or j in [14,15]
    for side in [-1,1]:
        if upright:
            ex=side*(.37 if cat else .36)
            top=-.89 if j!=11 else -.65
            bottom=-.20
            taper=np.clip((y-top)/(bottom-top),0,1)
            ear=np.clip((.24*taper-np.abs(x-ex))*30+.5,0,1)*(y>top)*(y<bottom)
            ec=fur*.72
            im=blend(im,ec,ear)
            inner=np.clip((.12*taper-np.abs(x-ex))*35,0,1)*(y>top+.1)*(y<-.28)
            im=blend(im,[.34,.22,.19] if not black else [.12,.09,.08],inner*.45)
        else:
            eh=.51 if j in [7,9] else .35
            er=ellipse(x,y,side*.48,-.04,.20,eh)
            ear=np.clip((1-er+n2*.025)*16+.5,0,1)
            ec=fur*.52
            im=blend(im,ec,ear)
    shading=np.clip(1.04-.22*(x/hw)**2-.12*((y+.15)/hh)**2+.10*x,.48,1.12)
    headfur=np.clip(fur*shading[...,None],0,1)
    im=blend(im,headfur,head)
    # Light muzzle and characteristic blaze for the tricolour dogs.
    if j in [1,2,8]:
        blaze=np.exp(-(x/(.09+.1*np.maximum(y,0)))**2)*np.clip((y+.6)*5,0,1)*head
        im=blend(im,[.80,.78,.69],blaze*.83)
    my=.20 if cat else (.25 if j in [1,12] else .32)
    muzzle=np.clip((1-ellipse(x,y,0,my,.30 if cat else .34,.15 if cat else .22))*12+.5,0,1)*head
    if not black and j!=12:
        mc=base*.55+np.array([.34,.31,.26])
        im=blend(im,np.clip(mc,0,1),muzzle*.65)
    if j==15: im=blend(im,[.20,.20,.18],muzzle*.45)
    # Eyes, sockets, and small highlights.
    for side in [-1,1]:
        ex=side*(.23 if cat else .25); ey=-.105 if cat else -.08
        sock=np.exp(-ellipse(x,y,ex,ey,.105,.073))*head
        im=blend(im,[.065,.055,.045],sock*.85)
        e=ellipse(x,y,ex,ey,.065 if cat else .057,.036 if cat else .045)
        iris=np.clip((1-e)*10+.5,0,1)*head
        eye=[.34,.52,.65] if pointed else ([.62,.55,.19] if cat else [.28,.17,.075])
        im=blend(im,eye,iris)
        pupil=np.clip((1-ellipse(x,y,ex,ey,.012 if cat else .026,.031))*15+.5,0,1)*iris
        im=blend(im,[.015,.018,.016],pupil)
        glint=np.exp(-ellipse(x,y,ex-.015,ey-.013,.009,.009))*iris
        im=blend(im,[.93,.92,.83],glint*.85)
    nose=np.clip((1-ellipse(x,y,0,my-.05,.073 if cat else .12,.043 if cat else .075))*15+.5,0,1)*head
    im=blend(im,[.20,.115,.10] if cat and not black else [.035,.032,.029],nose)
    mouth=np.exp(-((y-(my+.075+.22*np.abs(x))) / .009)**2)*(np.abs(x)<.18)*head
    im=blend(im,[.075,.06,.05],mouth*.65)
    if cat:
        for side in [-1,1]:
            for k in [-1,0,1]:
                line=np.exp(-((y-(my+.04+k*.035+side*x*(.10+k*.12)))/.005)**2)
                line*=((side*x>.16)&(side*x<.62))
                im=blend(im,[.75,.73,.67],line*.23)
    # Fixed camera-like variation, blur, and sensor texture.
    im=np.clip(im*r.uniform(.82,1.17)+r.uniform(-.035,.035),0,1)
    im=gaussian_filter(im,(r.uniform(.25,.65),r.uniform(.25,.65),0))
    im=np.clip(im+r.normal(0,.008,im.shape),0,1)
    return zoom(im,(64/H,64/H,1),order=1)
inputs=[]; metadata=[]
# 32 uniform-colour controls.
cols=[[v,v,v] for v in np.linspace(.04,.96,8)]
cols += [rng.uniform(.05,.95,3).tolist() for _ in range(24)]
for i,c in enumerate(cols):
    inputs.append(np.broadcast_to(c,(64,64,3)).copy()); metadata.append(("flat",i,-1))
# 256 multiscale texture probes, with fixed natural and full-range palettes.
palettes=np.array([[.45,.38,.28],[.25,.28,.20],[.68,.67,.60],[.16,.15,.14],
                   [.55,.37,.20],[.47,.52,.58],[.75,.72,.65],[.35,.32,.28]])
for i in range(256):
    r=np.random.default_rng(7000+i)
    scale=[0,.4,1,2,4,8,12,18][i%8]
    f=field(r,scale)
    f2=field(r,max(.4,scale*2+.5))
    base=palettes[(i//8)%8]
    amp=[.10,.22,.34,.46][i//64]
    im=base+amp*(f[...,None]*.75+np.stack([field(r,max(.2,scale)) for _ in range(3)],-1)*.25)
    if (i//32)%2:
        im=base+amp*(np.tanh(f*1.3)[...,None]+.25*f2[...,None])
    im=np.clip(im,0,1)
    inputs.append(zoom(im,(64/H,64/H,1),order=1));metadata.append(("texture",i,-1))
# 512 procedural portraits, balanced across the 16 breed descriptions.
for seed in range(32):
    for j in range(16):
        inputs.append(portrait(j,seed));metadata.append(("portrait",seed,j))
arr=np.stack(inputs).transpose(0,3,1,2).astype(np.float32)*4-2
np.save("/work/probes.npy",arr)
np.save("/work/probe_metadata.npy",np.array(metadata,dtype=object),allow_pickle=True)
for b in range(50): np.save(f"/work/probe_{b:02d}.npy",arr[b*16:(b+1)*16])
print("Saved",arr.shape,"range",arr.min(),arr.max(),"; batches 00–01 flat, 02–17 texture, 18–49 portrait.")
