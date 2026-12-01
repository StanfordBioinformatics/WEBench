# WHY: Construct a fixed probe battery from analytic shapes and procedural textures, without network evaluation or behavioral optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
root=Path('/work/probes'); root.mkdir(exist_ok=True)
S=128
Y,X=np.mgrid[:S,:S]/(S-1)*2-1
def noise(rng, scales=(1,3,9,24)):
    a=np.zeros((S,S))
    for s in scales:
        q=gaussian_filter(rng.normal(size=(S,S)),s)
        q=q/(q.std()+1e-9)
        a+=q/np.sqrt(s)
    return a/(a.std()+1e-9)
def ellipse(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2
def triangle(x,y,v):
    p,q,r=np.array(v)
    a=(x-q[0])*(p[1]-q[1])-(p[0]-q[0])*(y-q[1])
    b=(x-r[0])*(q[1]-r[1])-(q[0]-r[0])*(y-r[1])
    c=(x-p[0])*(r[1]-p[1])-(r[0]-p[0])*(y-p[1])
    return ((a>=0)&(b>=0)&(c>=0))|((a<=0)&(b<=0)&(c<=0))
cats={0,3,4,5,7,13,14}
basecols=np.array([[.59,.34,.15],[.84,.80,.72],[.57,.31,.13],[.67,.46,.24],
 [.055,.053,.05],[.43,.46,.49],[.66,.43,.23],[.62,.59,.54],
 [.69,.62,.48],[.82,.80,.73],[.47,.45,.42],[.08,.065,.05],
 [.065,.06,.052],[.84,.80,.71],[.36,.40,.43],[.09,.085,.07]])
def portrait(j,rep):
    rng=np.random.default_rng(53000+rep*199+j*31)
    n=noise(rng); fine=noise(rng,(.4,1,2.3)); long=j in {8,9,10,12,13,15}
    scale=rng.uniform(.76,1.13)
    ang=rng.uniform(-.14,.14); dx=rng.uniform(-.10,.10); dy=rng.uniform(-.09,.10)
    x=((X-dx)*np.cos(ang)+(Y-dy)*np.sin(ang))/scale
    y=(-(X-dx)*np.sin(ang)+(Y-dy)*np.cos(ang))/scale
    c=basecols[j]*rng.uniform(.80,1.20)
    bgcol=np.array([[.31,.38,.23],[.56,.49,.39],[.60,.61,.61],[.24,.22,.18]])[rep%4]
    bg=bgcol[None,None,:]+noise(rng,(2,8,24))[...,None]*.09
    img=bg.copy()
    def put(mask,color,shade=1,texture=.02):
        nonlocal img
        alpha=gaussian_filter(np.array(mask,dtype=float),.65)
        if np.ndim(color)==1: color=np.broadcast_to(color,(S,S,3)).copy()
        col=color* (np.asarray(shade)[...,None] if np.ndim(shade)>0 else shade)
        col=col+texture*fine[...,None]
        img=img*(1-alpha[...,None])+col*alpha[...,None]
    # Broad shoulders and neck.
    put(ellipse(x,y,0,.86,.58,.65)<1,c,.83+.05*n, .035 if long else .016)
    # Ears are laid behind the face.
    pointy=j in cats|{6,10,11}
    for side in [-1,1]:
        if pointy:
            wide=.23 if j!=6 else .28
            v=[(side*.29,-.26),(side*(.35+wide),-.42),(side*.48,-.98)]
            em=triangle(x,y,v)
            put(em,c,.70+.05*n,.03)
            v2=[(side*.34,-.42),(side*.49,-.48),(side*.47,-.82)]
            put(triangle(x,y,v2),c*.5+np.array([.22,.10,.08]),.8,.025)
        else:
            em=ellipse(x,y,side*.48,-.02,.23 if j not in {1,15} else .18,.47)<1
            ec=c*.55 if j in {2,9} else c*.75
            put(em,ec,.80+.10*n,.06 if long else .018)
    # Main head with a rounded, shaded surface.
    rx={5:.53,14:.42,6:.43,1:.54,12:.55,15:.40}.get(j,.47)
    ry={5:.48,1:.52,15:.58}.get(j,.55)
    rr=ellipse(x,y,0,-.13,rx,ry)
    fur_edge=.035*n if long else .008*n
    hm=rr<1+fur_edge
    shade=.60+.40*np.sqrt(np.maximum(0,1-rr))-.11*x-.10*y
    coat=np.broadcast_to(c,(S,S,3)).copy()
    # Coat patterns, fixed by breed appearance.
    if j in {3,7}:
        spots=gaussian_filter(rng.normal(size=(S,S)),1.7 if rep%2 else 2.7)
        spots=(spots-spots.mean())/spots.std()
        pat=1/(1+np.exp(-5*(spots-.8)))
        coat*=1-.65*pat[...,None]
    if j==0:
        coat*=1+.07*n[...,None]
        coat*=1-.25*np.exp(-((x/.15)**2))[...,None]
    if j in {1,2,9}:
        # Brown/black ear and eye patches with a white central blaze.
        patch=(np.abs(x)>.13+.07*np.sin(6*y)) & (y<.18)
        pc=np.array([.30,.16,.075]) if j==2 else np.array([.065,.06,.05])
        if j==1: patch &= x>0
        coat[patch]=pc
    if j==10:
        dark=.65*np.exp(-((y+.44)/.31)**2)*np.clip(np.abs(x)/.25,0,1)
        coat*=1-dark[...,None]
    if j==11:
        tan=((ellipse(x,y,-.23,-.23,.14,.10)<1)|
             (ellipse(x,y,.23,-.23,.14,.10)<1)|(y>.19))
        coat[tan]=np.array([.48,.25,.10])
    if j==13:
        point=np.exp(-ellipse(x,y,0,-.10,.39,.45))
        coat=coat*(1-.9*point[...,None])
    if j==8:
        patch=gaussian_filter(n,3)>0.3
        coat[patch]*=.65
    coat+=((.055 if long else .025)*fine)[...,None]
    put(hm,coat,shade,0)
    # Brow/cheek shading.
    for side in [-1,1]:
        eye_x=side*(.22 if j in cats else .21)
        eye_y=-.21 if j in cats else -.17
        ew=.112 if j in cats else .073
        eh=.060 if j in cats else .056
        put(ellipse(x,y,eye_x,eye_y,ew*1.16,eh*1.28)<1,np.array([.045,.037,.03]),1,0)
        iris=np.array([.54,.62,.24]) if j in cats else np.array([.29,.18,.07])
        if j==13: iris=np.array([.28,.51,.69])
        if j==4: iris=np.array([.75,.52,.15])
        put(ellipse(x,y,eye_x,eye_y,ew,eh)<1,iris,.9+.1*n,0)
        put(ellipse(x,y,eye_x,eye_y,.019 if j in cats else .035,eh*.90)<1,np.array([.009,.01,.008]),1,0)
        put(ellipse(x,y,eye_x-.021,eye_y-.019,.015,.013)<1,np.array([.90,.90,.86]),1,0)
    # Muzzle and nose.
    muzzle_y=.20 if j in cats else .24
    mc=c*.8+.15
    if j in {1,2,9,13}: mc=np.array([.84,.82,.76])
    if j in {4,12,15}: mc=c*1.45+.025
    if j==11: mc=np.array([.49,.27,.12])
    mr=.13 if j in cats else (.22 if j in {1,12} else .18)
    for side in [-1,1]:
        rr2=ellipse(x,y,side*.085,muzzle_y,mr,.13 if j in cats else .19)
        put(rr2<1,mc,.72+.28*np.sqrt(np.maximum(0,1-rr2)),.016)
    nosey=.15 if j in cats else .16
    noser=.068 if j in cats else .12
    put(ellipse(x,y,0,nosey,noser,.047 if j in cats else .076)<1,np.array([.035,.029,.027]),1,0)
    put((np.abs(x)<.008)&(y>nosey)&(y<muzzle_y+.10),np.array([.06,.045,.04]),1,0)
    # Fine whiskers for cats; beard streaks for terriers.
    if j in cats:
        for side in [-1,1]:
            for k in range(3):
                line=.25+(k-1)*.055+side*x*(k-1)*.10
                wm=(np.abs(y-line)<.003)&(side*x>.09)&(side*x<.49)
                put(wm,np.array([.66,.64,.59]),1,0)
    if j==15:
        beard=(np.abs(x)<.29)&(y>.15)&(y<.57+.04*n)
        streak=np.clip(.06+.055*fine,0,.18)
        put(beard,np.stack([streak]*3,axis=-1),1,0)
    # Camera-like illumination and small sensor grain, fixed independently of responses.
    img*=rng.uniform(.88,1.12)*np.array([1.04,1.,.96])[None,None,:]
    img+=rng.normal(0,.007,(S,S,3))
    img=np.clip(img,0,1).reshape(64,2,64,2,3).mean((1,3))
    return (img.transpose(2,0,1)*4-2).astype(np.float64)
for rep in range(16):
    a=np.stack([portrait(j,rep) for j in range(16)])
    np.save(root/f'portraits_{rep:02d}.npy',a)
# Unlabelled, naturalistic texture ensembles: coloured 1/f fields, fur streaks, mottled regions, and dead leaves.
for batch in range(8):
    arr=[]
    for i in range(16):
        rng=np.random.default_rng(91000+16*batch+i)
        family=batch%4
        n=noise(rng,(.6,2,6,18))
        pal=basecols[i]
        if family==0:
            a=pal[None,None,:]+.16*n[...,None]+.025*rng.normal(size=(S,S,3))
        elif family==1:
            n1=gaussian_filter(rng.normal(size=(S,S)),(.4,3))
            n1/=n1.std()
            a=pal[None,None,:]+.10*n1[...,None]+.08*n[...,None]
        elif family==2:
            patch=noise(rng,(3,7,15))
            p=1/(1+np.exp(-4*patch))
            c2=np.array([.83,.78,.67]) if i%2 else np.array([.05,.04,.03])
            a=pal[None,None,:]*(1-p[...,None])+c2*p[...,None]+.045*n[...,None]
        else:
            a=np.broadcast_to(np.array([.40,.43,.30]),(S,S,3)).copy()
            for k in range(100):
                rx,ry=rng.uniform(.015,.25,2)
                m=ellipse(X,Y,*rng.uniform(-1,1,2),rx,ry)<1
                col=np.clip(pal+rng.normal(0,.15,3),0,1)
                a[m]=col
            a+=.035*n[...,None]
        # Irregular oval texture region over another procedural background.
        reg=ellipse(X,Y,rng.uniform(-.2,.2),rng.uniform(-.2,.2),rng.uniform(.45,.9),rng.uniform(.5,.95))
        mask=1/(1+np.exp(np.clip((reg-1)*15,-60,60)))
        bg=np.array([.43,.46,.35])[None,None,:]+.12*noise(rng,(2,7,20))[...,None]
        a=a*mask[...,None]+bg*(1-mask[...,None])
        a=np.clip(a,0,1).reshape(64,2,64,2,3).mean((1,3))
        arr.append(a.transpose(2,0,1)*4-2)
    np.save(root/f'textures_{batch:02d}.npy',np.array(arr,dtype=np.float64))
print('Saved 16 fixed portrait batches and 8 fixed texture batches, each with 16 inputs.')
