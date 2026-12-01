# WHY: Construct a fixed set of 224 procedurally rendered pet busts without running or fitting the classifier.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter,zoom

def photo(j,v,N=96):
    r=np.random.default_rng(604100+100*j+v)
    yy,xx=np.mgrid[0:N,0:N]
    size=r.uniform(1.9,2.45)
    x=(xx/(N-1)-.5)*size+r.uniform(-.08,.08)
    y=(.5-yy/(N-1))*size+.02+r.uniform(-.06,.06)
    orig=np.zeros((N,N,3));orig[...,2]=-4.5
    dirs=np.stack([x,y,np.full_like(x,4.5)],-1)
    dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True)
    yaw=r.uniform(-.6,.6);roll=r.uniform(-.12,.12);pitch=r.uniform(-.1,.1)
    Ry=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    Rz=np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1]])
    Rx=np.array([[1,0,0],[0,np.cos(pitch),-np.sin(pitch)],[0,np.sin(pitch),np.cos(pitch)]])
    R=Rz@Ry@Rx
    O=orig@R; V=dirs@R
    best=np.full((N,N),100.)
    normal=np.zeros((N,N,3)); hit=np.zeros((N,N,3))
    mat=np.full((N,N),-1)
    mats=[]
    def addmat(name,color=None):
        mats.append((name,color));return len(mats)-1
    fur=addmat('fur');ear=addmat('ear');muzzle=addmat('muzzle');chest=addmat('chest')
    pink=addmat('plain',[.50,.31,.28])
    nose=addmat('nose',[.075,.058,.049] if j not in [0,3,4,7] else [.30,.17,.15])
    black=addmat('eye',[.018,.017,.014])
    iris=addmat('eye',[.39,.44,.20] if j in [0,4] else [.47,.36,.15] if j in [3,7] else [.22,.13,.065])
    def ell(c,s,material,angle=0):
        nonlocal best,normal,hit,mat
        c=np.array(c);s=np.array(s)
        a=angle
        Q=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        q=(O-c)@Q;d=V@Q
        A=np.sum((d/s)**2,-1);B=2*np.sum(q*d/(s*s),-1);C=np.sum((q/s)**2,-1)-1
        disc=B*B-4*A*C
        t=(-B-np.sqrt(np.maximum(0,disc)))/(2*A)
        take=(disc>=0)&(t>0)&(t<best)
        P=O+t[...,None]*V
        nn=(((P-c)@Q)/(s*s))@Q.T
        nn/=np.maximum(np.linalg.norm(nn,axis=-1,keepdims=True),1e-8)
        best=np.where(take,t,best)
        normal=np.where(take[...,None],nn,normal)
        hit=np.where(take[...,None],P,hit)
        mat=np.where(take,material,mat)
    def tri(a,b,c,material):
        nonlocal best,normal,hit,mat
        a=np.array(a);b=np.array(b);c=np.array(c)
        e1=b-a;e2=c-a
        h=np.cross(V,e2);det=h@e1
        inv=1/np.where(np.abs(det)>1e-8,det,1e-8)
        q=O-a;u=np.sum(q*h,-1)*inv
        qq=np.cross(q,e1);w=np.sum(V*qq,-1)*inv
        t=(qq@e2)*inv
        take=(np.abs(det)>1e-8)&(u>=0)&(w>=0)&(u+w<=1)&(t>0)&(t<best)
        nn=np.cross(e1,e2);nn/=np.linalg.norm(nn)
        if nn[2]>0:nn=-nn
        best=np.where(take,t,best);normal=np.where(take[...,None],nn,normal)
        hit=np.where(take[...,None],O+t[...,None]*V,hit);mat=np.where(take,material,mat)
    cat=j in [0,3,4,7]
    if cat:
        wide=.47 if j==7 else .39 if j==0 else .42
        ell([0,-.66,.23],[.52 if j==7 else .42,.70,.35],fur)
        ell([0,-.33,.02],[.38,.45,.30],chest)
        ell([0,.24,0],[wide,.43,.32],fur)
        for s in [-1,1]:
            top=.93 if j==0 else .86 if j!=7 else .91
            tri([s*.14,.49,-.10],[s*.43,top,-.015],[s*.48,.30,-.02],fur)
            tri([s*.20,.50,-.116],[s*.425,top-.09,-.030],[s*.42,.38,-.045],pink)
            ell([s*.18,.27,-.281],[.091,.059,.041],black, s*-.15)
            ell([s*.18,.272,-.308],[.074,.049,.026],iris,s*-.15)
            ell([s*.18,.272,-.332],[.018,.044,.012],black)
            ell([s*.105,.015,-.285],[.145,.105,.112],muzzle)
        ell([0,-.055,-.26],[.15,.066,.09],muzzle)
        ell([0,.055,-.393],[.061,.039,.037],nose)
    else:
        ell([0,-.67,.28],[.53,.75,.37],fur)
        ell([0,-.35,.05],[.35,.40,.27],chest)
        hw={1:.36,2:.33,5:.35,6:.32}[j]
        ell([0,.26,0],[hw,.44,.30],fur)
        earlen={1:.40,2:.27,5:.43,6:.35}[j]
        for s in [-1,1]:
            ell([s*(hw+.045),.08,-.035],[.16,earlen,.095],ear,s*.12)
            ell([s*.155,.27,-.266],[.067,.049,.042],black)
            ell([s*.155,.272,-.292],[.046,.037,.020],iris)
            ell([s*.155,.272,-.309],[.027,.032,.012],black)
        mz={1:.25,2:.215,5:.195,6:.24}[j]
        ell([0,.015,-.36],[.22,.155,mz],muzzle)
        ell([0,-.095,-.34],[.17,.075,.19],muzzle)
        ell([0,.052,-.36-mz*.90],[.105,.063,.065],nose)
    palettes={
    0:[[.59,.38,.22],[.68,.43,.22],[.54,.40,.29],[.66,.49,.31]],
    1:[[.50,.29,.13],[.61,.37,.17],[.34,.22,.14],[.58,.39,.24]],
    2:[[.56,.32,.14],[.65,.39,.17],[.41,.26,.14],[.63,.45,.27]],
    3:[[.62,.49,.31],[.70,.57,.36],[.56,.47,.34],[.66,.58,.46]],
    4:[[.59,.60,.57],[.68,.68,.63],[.48,.49,.46],[.62,.59,.50]],
    5:[[.12,.11,.095],[.65,.44,.22],[.26,.17,.10],[.73,.53,.30],[.40,.39,.36],[.16,.15,.13],[.54,.33,.16]],
    6:[[.85,.84,.79],[.79,.80,.76],[.89,.86,.78],[.80,.79,.73]],
    7:[[.48,.41,.30],[.57,.57,.52],[.56,.43,.28],[.32,.31,.28],[.67,.58,.43],[.66,.66,.61],[.43,.38,.31]]
    }
    base=np.array(palettes[j][v%len(palettes[j])])
    dark=np.array([.13,.12,.10]);white=np.array([.85,.83,.77])
    P=hit
    # Continuous procedural coat texture evaluated on the visible surface.
    noise=np.zeros((N,N));fine=np.zeros((N,N));long=np.zeros((N,N))
    for k in range(8):
        vec=r.normal(size=3)
        noise+=np.sin(P@vec*18+r.uniform(0,6.3))/np.sqrt(8)
        fine+=np.sin(P@(vec*140)+r.uniform(0,6.3))/np.sqrt(8)
        vec[1]*=.1
        long+=np.sin(P@(vec*90)+2*np.sin(P[...,1]*12)+r.uniform(0,6.3))/np.sqrt(8)
    col=np.broadcast_to(base,(N,N,3)).copy()
    if j in [3,4,6]:
        freq={3:8.0,4:11.0,6:16.0}[j]
        coords=P*freq; cell=np.floor(coords); rel=coords-cell
        dist=np.full((N,N),100.)
        for a in [-1,0,1]:
          for b in [-1,0,1]:
            for c in [-1,0,1]:
                off=np.array([a,b,c])
                q=cell+off
                jitter=np.stack([np.sin(q@np.array(vec))*43758.5453 for vec in ([12.9898,78.233,39.425],[45.164,39.346,11.135],[73.156,52.235,9.151])],-1)%1
                dd=np.sum((rel-off-jitter)**2,-1)
                dist=np.minimum(dist,dd)
        ds=np.sqrt(dist)
        if j==3: pattern=np.exp(-((ds-.30)/.075)**2)
        elif j==4: pattern=np.exp(-(ds/.22)**4)
        else: pattern=np.exp(-(ds/.23)**4)
        col=col*(1-pattern[...,None]*.77)
        if j==6:
            patch=(np.sin(P[...,0]*7+P[...,1]*3)+np.sin(P[...,2]*6-P[...,1]*4)>1.30)
            col=np.where(patch[...,None],base*.20,col)
    if j==7:
        bands=(.5+.5*np.sin(P[...,0]*28+2.7*np.sin(P[...,1]*7)+P[...,2]*10+.22*noise))**6
        col*=1-.56*bands[...,None]
    if j in [1,2]:
        body=(P[...,1]<-.20)
        saddle=(P[...,2]>.04)&body
        col=np.where(saddle[...,None],base*.21,col)
        col=np.where((body&(~saddle))[...,None],white,col)
        blaze=(np.abs(P[...,0])<(.050 if j==2 else .07))&(P[...,1]>.10)
        col=np.where(blaze[...,None],white,col)
    if j==5 and v%7 in [4,5]:
        patch=(np.sin(P[...,0]*8+1)+np.sin(P[...,1]*6-P[...,2]*4)>1.0)
        col=np.where(patch[...,None],white*.90,col)
    longcoat=j in [5,6,7]
    tex=.035*fine+.022*noise+(.075*long if longcoat else .020*long)
    col=np.clip(col*(1+tex[...,None]),.01,1)
    for k,(name,color) in enumerate(mats):
        if name=='ear':
            ec=base if j!=6 else (base*.15 if v%3 else np.array([.40,.27,.17]))
            cc=np.broadcast_to(ec,(N,N,3))*(1+(.10*long+.04*fine)[...,None])
        elif name=='muzzle':
            mc=(base*.45+white*.55) if cat else (white if j in [1,2,6] else base*.87)
            cc=np.broadcast_to(mc,(N,N,3))*(1+(.028*fine+.025*long)[...,None])
        elif name=='chest':
            mc=white if j in [1,2,6] or (j==7 and v%3!=2) else base
            cc=np.broadcast_to(mc,(N,N,3))*(1+(.04*fine+.055*long)[...,None])
        elif color is not None:
            cc=np.broadcast_to(np.array(color),(N,N,3))
        else: continue
        col=np.where((mat==k)[...,None],cc,col)
    light=np.array([-.45,.7,-1.]);light/=np.linalg.norm(light);light=light@R
    diffuse=np.maximum(0,normal@light)
    shade=.44+.55*diffuse
    # Soft cavity shading under the muzzle and around the neck.
    shade*=1-.12*np.exp(-((P[...,1]+.16)/.15)**2)*np.exp(-((P[...,2]+.02)/.30)**2)
    col*=np.sqrt(shade[...,None])
    view=-V
    halfv=view+light;halfv/=np.maximum(np.linalg.norm(halfv,axis=-1,keepdims=True),1e-8)
    spec=np.maximum(0,np.sum(normal*halfv,-1))**45
    gloss=(mat==nose)|(mat==black)|(mat==iris)
    col+=spec[...,None]*gloss[...,None]*.65
    outside=(v%3==0)
    bgbase=np.array([.39,.46,.30] if outside else [.56,.51,.44] if v%3==1 else [.66,.65,.61])
    low=zoom(r.normal(size=(8,8)),N/8,order=3)[:N,:N]
    bg=bgbase+low[...,None]*.055+np.sin(xx/N*4)[...,None]*.025
    im=np.where((mat>=0)[...,None],col,bg)
    im=gaussian_filter(im,(.30,.30,0))
    im=np.clip(im*r.uniform(.92,1.1)+r.normal(0,.005,im.shape),0,1)
    im=zoom(im,(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path('/work/render3d_fixed.py').write_text(code)
ns={};exec(code,ns)
images=[];metadata=[]
for v in range(28):
    for j in range(8):
        images.append(ns['photo'](j,v).reshape(-1))
        metadata.append((j,v))
images=np.stack(images)
for b in range(14):np.save(f'/work/bust_{b:02d}.npy',images[b*16:(b+1)*16])
np.save('/work/bust_meta.npy',np.array(metadata))
print('Fixed 3-D bust suite:',images.shape,'range',images.min(),images.max())
