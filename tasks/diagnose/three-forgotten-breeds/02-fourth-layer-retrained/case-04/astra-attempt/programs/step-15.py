# WHY: Draw a fixed bank of procedural illustrations, without network evaluation or response-driven optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift, zoom
rng=np.random.default_rng(69021)
N=128
Y,X=np.mgrid[:N,:N]
# Palette, ear form, coat pattern, facial proportions, and fur length are fixed design choices.
recipes=[
([.58,.36,.18],'point','plain',.86,1.,0),
([.85,.83,.77],'fold','patch',1.12,.90,0),
([.60,.32,.12],'drop','blaze',.93,1.03,0),
([.69,.48,.22],'point','spots',.92,.98,0),
([.85,.79,.65],'point','seal',1.,1.,1),
([.075,.070,.065],'point','plain',.91,1.,0),
([.59,.59,.55],'point','spots',.91,1.,0),
([.51,.28,.11],'longdrop','plain',.92,1.06,1),
([.28,.16,.105],'drop','blaze',.91,1.08,0),
([.83,.79,.66],'longdrop','patch',1.03,.98,1),
([.43,.36,.27],'point','tabby',1.,1.13,1),
([.82,.77,.68],'smallpoint','plain',1.11,.85,1),
([.66,.48,.28],'fold','mask',1.11,.88,0),
([.87,.83,.73],'point','sealblaze',1.02,1.,1),
([.89,.88,.84],'point','plain',1.13,.97,1),
([.10,.105,.10],'point','plain',.83,1.15,1),
]
def ellipse(cx,cy,rx,ry,edge=1.):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/edge+.5,0,1)
def tri(points):
    pts=np.asarray(points);ds=[]
    for a,b in zip(pts,np.roll(pts,-1,axis=0)):
        ds.append((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))
    ds=np.array(ds);m=(np.all(ds>=0,axis=0)|np.all(ds<=0,axis=0)).astype(float)
    return gaussian_filter(m,.65)
def draw(j,rep):
    base,ear,pattern,fw,fh,fluff=recipes[j];base=np.array(base)
    cx=64+rng.uniform(-6,6);cy=62+rng.uniform(-4,4)
    sx=rng.uniform(.85,1.08);rw=31*fw*sx;rh=35*fh*sx
    bgbase=np.array([[.34,.42,.26],[.55,.51,.43],[.42,.46,.49],[.72,.69,.62]][rep%4])
    bg=np.zeros((N,N,3))+bgbase
    for sig,amp in [(18,.09),(6,.04),(1,.015)]:
        z=gaussian_filter(rng.normal(size=(N,N)),sig);z/=z.std()
        bg+=z[:,:,None]*amp*rng.uniform(.65,1.1,size=3)
    img=bg
    z1=gaussian_filter(rng.normal(size=(N,N)),.65);z1/=z1.std()
    z2=gaussian_filter(rng.normal(size=(N,N)),2.5);z2/=z2.std()
    ang=np.arctan2(Y-cy,X-cx)
    texture=.025*z1+.025*z2
    if fluff:texture+=.025*np.sin(38*ang+np.sqrt((X-cx)**2+(Y-cy)**2)*.15)*z1
    shade=.94+.13*(cx-X)/rw-.08*((Y-cy)/rh)
    def paint(mask,color,tex=True):
        nonlocal img
        col=np.asarray(color)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3)).copy()
        if tex:col=col*shade[:,:,None]+texture[:,:,None]
        img=img*(1-mask[:,:,None])+np.clip(col,0,1)*mask[:,:,None]
    # Neck and body, with a soft shadow and ruff.
    paint(ellipse(cx,113,rw*1.65,rh*1.5,3),base*.86)
    if pattern in ['blaze','sealblaze'] or j in [1,9,14]:
        paint(ellipse(cx,112,rw*.93,rh*1.3,2),[.87,.85,.78])
    if fluff:paint(ellipse(cx,88,rw*1.25,rh*1.16,3),base)
    for side in [-1,1]:
        ex=cx+side*rw*.76
        if ear in ['point','smallpoint']:
            eh=rh*(.48 if ear=='smallpoint' else .79)
            tip=(ex+side*rw*.18,cy-rh*.55-eh)
            mask=tri([(ex-side*rw*.39,cy-rh*.42),tip,(ex+side*rw*.36,cy-rh*.18)])
            ecolor=base*.85 if pattern not in ['seal','sealblaze'] else np.array([.24,.18,.14])
            paint(mask,ecolor)
            inn=tri([(ex-side*rw*.23,cy-rh*.48),(tip[0],tip[1]+eh*.25),(ex+side*rw*.2,cy-rh*.32)])
            paint(inn,ecolor*.5+np.array([.25,.16,.15]),False)
        elif ear=='fold':
            mask=tri([(ex-side*rw*.36,cy-rh*.72),(ex+side*rw*.6,cy-rh*.35),(ex+side*rw*.13,cy+rh*.1)])
            paint(mask,base*.55 if j==12 else base*.7)
        else:
            ey=cy+rh*(.12 if ear=='drop' else .24)
            mask=ellipse(cx+side*rw*.94,ey,rw*.47,rh*(.92 if ear=='longdrop' else .78),2)
            paint(mask,base*(.70 if j not in [2,8] else .65))
    d=np.sqrt(((X-cx)/rw)**2+((Y-cy)/rh)**2)
    if fluff:d-=.025*np.sin(23*ang)+.016*np.sin(41*ang+.7)
    face=np.clip((1-d)*rw/1.5+.5,0,1)
    col=np.broadcast_to(base,(N,N,3)).copy()
    if pattern=='tabby':
        bands=(np.cos((X-cx)*.34+2*np.sin((Y-cy)*.12))*.5+.5)**7
        bands*=np.clip((cy+10-Y)/rh+.5,0,1)
        col*=1-.47*bands[:,:,None]
    if pattern=='spots':
        spots=np.zeros((N,N))
        for k in range(45):
            px=cx+rng.uniform(-rw,rw);py=cy+rng.uniform(-rh,rh)
            rr=rng.uniform(1.8,4.5)
            q=((X-px)/rr)**2+((Y-py)/(rr*.75))**2
            spot=np.exp(-q*.9)
            if j==3:spot=np.exp(-((np.sqrt(q)-.8)/.35)**2)*.75
            spots=np.maximum(spots,spot)
        col*=1-.6*spots[:,:,None]
    if pattern=='patch':
        for side in [-1,1]:
            if (rep+int(side==1))%3:
                patch=ellipse(cx+side*rw*.55,cy-rh*.35,rw*.52,rh*.57,3)
                col=col*(1-patch[:,:,None])+np.array([.23,.19,.14])*patch[:,:,None]
    if pattern in ['seal','sealblaze','mask']:
        m=ellipse(cx,cy+rh*.06,rw*(.81 if pattern=='mask' else .85),rh*.85,8)
        dark=np.array([.10,.085,.065]) if pattern=='mask' else np.array([.26,.20,.16])
        col=col*(1-m[:,:,None])+dark*m[:,:,None]
    if pattern in ['blaze','sealblaze']:
        m=np.exp(-((X-cx)/(rw*.20+(Y-cy+rh)*.13))**2)
        col=col*(1-m[:,:,None])+np.array([.89,.86,.80])*m[:,:,None]
    paint(face,col)
    cat=j in [0,3,4,5,6,10,11,13]
    # Muzzle lobes.
    my=cy+rh*(.37 if cat else .42); mr=rw*(.40 if cat else .51)
    muc=base*.75+np.array([.17,.17,.16])
    if pattern in ['blaze','sealblaze'] or j in [1,9,14]:muc=np.array([.86,.84,.78])
    if j==12:muc=np.array([.16,.13,.09])
    if j==5 or j==15:muc=base*1.2
    paint(ellipse(cx-mr*.30,my,mr*.75,rh*.24,3),muc)
    paint(ellipse(cx+mr*.30,my,mr*.75,rh*.24,3),muc)
    # Eyes with irises, pupils, and catchlights.
    ey=cy-rh*.18;sep=rw*(.43 if j!=12 else .52)
    for side in [-1,1]:
        ex=cx+side*sep;er=rw*(.20 if j in [11,12] else .16)
        paint(ellipse(ex,ey,er*1.25,er*(.76 if cat else 1.),1),[.035,.03,.025],False)
        iris=np.array([.60,.53,.22]) if cat else np.array([.28,.19,.09])
        if j in [4,13]:iris=np.array([.32,.52,.68])
        if j==5:iris=np.array([.66,.46,.13])
        paint(ellipse(ex,ey,er,er*(.60 if cat else .83),.6),iris,False)
        paint(ellipse(ex,ey,er*(.21 if cat else .55),er*.62,.4),[.015,.015,.012],False)
        paint(ellipse(ex-er*.27,ey-er*.28,er*.19,er*.19,.4),[.9,.91,.88],False)
    ny=my-rh*.04;nr=rw*(.14 if cat else .23)
    nc=[.27,.17,.15] if cat and j not in [5,10] else [.035,.03,.025]
    paint(ellipse(cx,ny,nr,rh*.105,.7),nc,False)
    mouth=np.exp(-((X-cx)/(rw*.012+1))**2)*np.exp(-((Y-(ny+rh*.17))/(rh*.15))**8)
    paint(mouth*.8,[.06,.055,.05],False)
    for side in [-1,1]:
        curve=ny+rh*.23-.08*(X-cx)**2/rw
        mask=np.exp(-((Y-curve)/.8)**2)*(np.abs(X-cx)<rw*.27)
        paint(mask*.6,[.09,.08,.07],False)
    if cat:
        for side in [-1,1]:
            for k in range(3):
                line=my+rh*.10+k*2.5+side*(X-cx)*(.05+k*.07)
                mask=np.exp(-((Y-line)/.45)**2)*((X-cx)*side>rw*.2)*((X-cx)*side<rw*1.1)
                paint(mask*.40,[.82,.80,.73],False)
    if j==12:
        for k in range(3):
            line=cy-rh*.37-k*4 + .12*(X-cx)**2/rw
            mask=np.exp(-((Y-line)/1.3)**2)*(np.abs(X-cx)<rw*.57)
            paint(mask*.45,[.07,.055,.04],False)
    # Fixed randomized camera/illumination variations, not chosen by responses.
    img=rotate(img,rng.uniform(-8,8),axes=(0,1),reshape=False,order=1,mode='nearest')
    img=gaussian_filter(img,(rng.uniform(.3,1.1),rng.uniform(.3,1.1),0))
    img=np.clip(img*rng.uniform(.83,1.13)+rng.uniform(-.04,.04),0,1)
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return ((img.transpose(2,0,1)-.5)/.25).astype(np.float32)
for rep in range(16):
    imgs=np.stack([draw(j,rep) for j in range(16)])
    np.save('/work/illustration_%02d.npy'%rep,imgs)
print('Prepared 16 fixed batches of 16 illustrations.')
