# WHY: Build a second fixed procedural image modality from morphology and texture rules, with no network evaluations or score-driven optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, rotate
from scipy.special import expit
rng=np.random.default_rng(873611)
N=64
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
spec=[
([.79,.73,.62],[.24,.18,.14],'up','cat','point',1.7),
([.58,.34,.17],[.12,.09,.08],'fold','dog','mask',.6),
([.42,.45,.48],[.47,.49,.51],'up','cat','plain',.9),
([.65,.43,.24],[.79,.68,.49],'large','small','plain',.5),
([.55,.54,.48],[.72,.69,.60],'up','cat','spots',.6),
([.59,.34,.16],[.66,.41,.22],'long','dog','plain',2.4),
([.82,.81,.75],[.83,.82,.76],'long','dog','speckle',1.7),
([.89,.86,.76],[.88,.85,.76],'fold','large','plain',2.5),
([.69,.59,.45],[.83,.77,.63],'long','small','patch',3.0),
([.49,.31,.17],[.13,.11,.09],'fold','large','mask',2.8),
([.10,.09,.08],[.56,.33,.16],'up','small','tan',.4),
([.66,.53,.35],[.12,.10,.09],'fold','flat','mask',.5),
([.91,.89,.82],[.91,.89,.82],'up','dog','plain',2.7),
([.12,.12,.11],[.18,.18,.15],'up','small','plain',3.0),
([.67,.49,.43],[.73,.57,.50],'large','cat','wrinkle',.03),
([.73,.58,.37],[.79,.66,.46],'fold','dog','plain',3.1)]
def noise(sy,sx):
    a=gaussian_filter(rng.normal(size=(N,N)),(sy,sx))
    return a/(a.std()+1e-9)
images=[]
for j,(co,mu,et,ft,mark,fur) in enumerate(spec):
  for n in range(16):
    # Eight close-ups and eight whole-body portraits.
    whole=n>=8
    bgc=np.array([[.31,.38,.20],[.59,.55,.48],[.72,.72,.68],[.24,.26,.27]])[n%4]
    bg=.055*noise(5,5)+.015*noise(.7,.7)
    im=np.clip(bgc[:,None,None]+bg[None],0,1)
    coat=np.clip(np.array(co)*rng.uniform(.80,1.15)+rng.normal(0,.025,3),.025,.96)
    muzzle=np.clip(np.array(mu)*rng.uniform(.85,1.12),.025,.97)
    polar=rng.normal(size=(400,200))
    polar=gaussian_filter(polar,(.7,2+4*fur),mode=('wrap','reflect'))
    polar/=polar.std()
    flecks=noise(.8,.8)
    broad=noise(4,4)
    spotfield=noise(1.1,1.1)
    light=rng.uniform(-.22,.22)
    def blend(a,c):
        a=np.clip(a,0,1)[None]
        c=np.asarray(c)
        if c.ndim==1:c=c[:,None,None]
        im[:]=im*(1-a)+np.clip(c,0,1)*a
    def ell(cx,cy,rx,ry,c,hair=True,marking=False,shade=.13):
        dx=(X-cx)/rx; dy=(Y-cy)/ry
        rr=np.sqrt(dx*dx+dy*dy)
        theta=(np.arctan2(dy,dx)+np.pi)/(2*np.pi)
        tex=map_coordinates(polar,[theta*399,np.minimum(rr*75,199)],order=1,mode='wrap')
        edge=(.004+.012*fur)*(tex+.4*flecks) if hair else 0
        a=expit((1-rr+edge)/(.014 if hair else .018))
        col=np.asarray(c)[:,None,None]+shade*(np.sqrt(np.maximum(1-rr*rr,0))-.45)[None]+light*(X-cx)[None]
        if hair:
            amp=.022+.023*min(fur,3)
            col=col+amp*tex[None]+.025*broad[None]+.014*flecks[None]
        if marking and mark in ['spots','speckle']:
            m=expit((spotfield-(.65 if mark=='spots' else 1.0))*10)
            col=col*(1-.78*m[None])
        if marking and mark=='patch':
            m=expit((broad-.2)*7)
            col=col*(1-.72*m[None])
        blend(a,col)
    def tri(pts,c,hair=True):
        p=np.array(pts); v=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            v.append((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))
        v=np.stack(v); d=np.maximum(v.min(0),(-v).min(0))
        a=expit((d+(.003*fur*flecks if hair else 0))/.004)
        blend(a,np.asarray(c)[:,None,None]+(.025*flecks+.025*broad)[None])
    if whole:
        # Body, legs and tail; head remains visible but occupies less of the frame.
        by=.36; bx=.19
        for lx in [-.28,-.08,.48,.65]:
            ell(lx,.68,.07+.012*fur,.29,coat*.86,marking=True,shade=.08)
        ell(bx,by,.62,.30+.02*fur,coat,marking=True,shade=.14)
        for t in np.linspace(0,1,9):
            ell(.68+.21*t,.28-.32*t,.065+.012*fur,.09,coat*.91,shade=.06)
        hx=-.45; hy=-.18; scale=rng.uniform(.58,.72)
    else:
        hx=rng.uniform(-.06,.06); hy=rng.uniform(.03,.12); scale=rng.uniform(1.15,1.55)
        ell(hx,.98,.65,.63,coat,marking=True,shade=.14)
    rx=(.41 if ft in ['cat','small','flat'] else .47)*scale
    ry=(.46 if ft=='flat' else .52 if ft=='cat' else .58)*scale
    def E(cx,cy,ax,ay,c,**kw): ell(hx+cx*scale,hy+cy*scale,ax*scale,ay*scale,c,**kw)
    def TR(points,c): tri([(hx+a*scale,hy+b*scale) for a,b in points],c)
    for side in [-1,1]:
        ec=coat*(.60 if mark in ['point','mask','tan','speckle'] else .89)
        if et in ['up','large']:
            top=-.90 if et=='large' else -.73
            TR([(side*.17,-.25),(side*.47,-.23),(side*.37,top)],ec)
            TR([(side*.24,-.31),(side*.405,-.30),(side*.37,top+.12)],ec*.64+np.array([.12,.055,.05]))
        else:
            E(side*.43,-.00 if et=='long' else -.22,.21 if et=='long' else .19,.60 if et=='long' else .26,ec,shade=.11)
    ell(hx,hy,rx,ry,coat,marking=True,shade=.19)
    if mark=='point':
        E(0,.02,.33,.35,np.array([.22,.16,.12]),shade=.10)
    if mark=='wrinkle':
        for k in range(5):
            wx=(X-hx)/scale; wy=(Y-hy)/scale
            line=-.30+k*.038+.20*wx**2
            a=np.exp(-((wy-line)/.009)**2)*expit((.32-np.abs(wx))/.02)
            blend(a*.15,coat*.6)
    my=.26 if ft in ['cat','flat'] else .36
    if mark=='mask': E(0,my-.03,.31,.27,muzzle*.7,shade=.06)
    if ft=='cat':
        for side in [-1,1]: E(side*.075,my,.12,.11,muzzle,shade=.07)
    else:
        E(0,my,.26 if ft=='flat' else .25,.17 if ft=='flat' else .25,muzzle,shade=.13)
    for side in [-1,1]:
        if mark=='tan': E(side*.20,-.14,.12,.07,muzzle,shade=.05)
        erx=.088 if ft in ['cat','small','flat'] else .072
        ery=.044 if ft=='cat' else .057
        E(side*.20,-.06,erx*1.2,ery*1.25,[.045,.038,.032],hair=False,shade=.01)
        iris=([.23,.46,.62] if j==0 else [.50,.51,.23]) if ft=='cat' else [.27,.18,.10]
        E(side*.20,-.06,erx*.85,ery*.85,iris,hair=False,shade=.05)
        E(side*.20,-.06,.022 if ft=='cat' else erx*.6,ery*.78,[.012,.014,.012],hair=False,shade=0)
        E(side*.20-.018,-.078,.012,.009,[.85,.88,.86],hair=False,shade=0)
    ny=my-.02 if ft=='cat' else my-.075
    nc=[.25,.135,.13] if ft=='cat' and mark!='point' else [.025,.025,.023]
    E(0,ny,.057 if ft=='cat' else .095,.037 if ft=='cat' else .065,nc,hair=False,shade=.025)
    E(-.018,ny-.025,.021,.01,np.array(nc)+.10,hair=False,shade=0)
    wx=(X-hx)/scale; wy=(Y-hy)/scale
    line=my+.10+.12*(wx/.25)**2
    mouth=np.exp(-((wy-line)/.011)**2)*(np.abs(wx)<.22)
    blend(mouth*.85,[.045,.038,.03])
    if fur>2:
        # Facial fringe and beard: narrow coherent light/dark strands.
        fringe=expit((-.12-wy)/.035)*expit((wy+.30)/.035)*expit((.35-np.abs(wx))/.025)
        strands=(noise(2.5,.28)>0).astype(float)
        blend(fringe*strands*.32,coat[:,None,None]+.045*flecks[None])
    if ft=='cat':
        for side in [-1,1]:
            for k in range(3):
                line=my+.02+k*.035+(wx-side*.11)*side*(k-1)*.20
                a=np.exp(-((wy-line)/.004)**2)*(side*wx>.11)*(side*wx<.57)
                blend(a*.4,[.82,.80,.72])
    im=rotate(im,rng.uniform(-9,9),axes=(1,2),reshape=False,mode='nearest',order=1)
    im=gaussian_filter(im,(0,.25,.25))
    images.append(np.clip(im*4-2,-2,2).astype(np.float32))
images=np.stack(images)
np.save('/work/fur_portraits.npy',images)
for j in range(16): np.save(f'/work/fur_{j}.npy',images[16*j:16*(j+1)])
print("Prepared 256 fixed fur/whole-body probes.")
