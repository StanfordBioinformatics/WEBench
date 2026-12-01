# WHY: Prepare a fixed, non-adaptive probe library using procedural textures and hand-designed breed morphology.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from scipy.special import expit
rng=np.random.default_rng(916604)
T=np.load('/work/textures.npy')
for k in range(8): np.save(f'/work/texture_{k}.npy',T[16*k:16*(k+1)])
N=64
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
# base coat, muzzle, ear type, face type, markings, fur length
spec=[
([.79,.73,.62],[.24,.18,.14],'up','cat','point',1.7),
([.58,.34,.17],[.12,.09,.08],'fold','dog','mask',.6),
([.42,.45,.48],[.47,.49,.51],'up','cat','plain',.9),
([.65,.43,.24],[.79,.68,.49],'large','small','plain',.5),
([.55,.54,.48],[.72,.69,.60],'up','cat','spots',.6),
([.59,.34,.16],[.66,.41,.22],'long','dog','plain',1.8),
([.82,.81,.75],[.83,.82,.76],'long','dog','speckle',1.2),
([.89,.86,.76],[.88,.85,.76],'fold','large','plain',2.0),
([.69,.59,.45],[.83,.77,.63],'long','small','patch',2.5),
([.49,.31,.17],[.13,.11,.09],'fold','large','mask',2.1),
([.10,.09,.08],[.56,.33,.16],'up','small','tan',.4),
([.66,.53,.35],[.12,.10,.09],'fold','flat','mask',.5),
([.91,.89,.82],[.91,.89,.82],'up','dog','plain',2.3),
([.12,.12,.11],[.18,.18,.15],'up','small','plain',2.3),
([.67,.49,.43],[.73,.57,.50],'large','cat','wrinkle',.05),
([.73,.58,.37],[.79,.66,.46],'fold','dog','plain',2.8)]
def normnoise(sy,sx):
    a=gaussian_filter(rng.normal(size=(N,N)),(sy,sx))
    return a/(a.std()+1e-9)
imgs=[]
labels=[]
for j,(co,mu,et,ft,mark,fur) in enumerate(spec):
  for n in range(16):
    x=X-rng.uniform(-.08,.08); y=Y-rng.uniform(-.05,.06)
    zoom=rng.uniform(.78,1.17); x=x/zoom; y=y/zoom
    bgc=np.array([[.30,.36,.20],[.56,.51,.43],[.68,.67,.62],[.25,.29,.32]])[n%4]
    bgc=np.clip(bgc+rng.normal(0,.035,3),.05,.95)
    bg=normnoise(4,4)*.06+normnoise(.8,.8)*.015
    im=np.clip(bgc[:,None,None]+bg[None],0,1)
    coat=np.clip(np.array(co)*rng.uniform(.83,1.12)+rng.normal(0,.018,3),.02,.96)
    muzzle=np.clip(np.array(mu)*rng.uniform(.9,1.1),.02,.98)
    short=normnoise(.4,1.2)
    long=normnoise(2.5,.35)
    texture=.023*short+.013*min(fur,2.5)*long+.018*normnoise(3,3)
    edge=normnoise(.5,.5)*(.003+.008*fur)
    def blend(alpha,c,shade=0):
        nonlocal_dummy=0
        color=np.asarray(c)
        if color.ndim==1: color=color[:,None,None]+texture[None]+np.asarray(shade)[None]
        alpha=np.clip(alpha,0,1)[None]
        im[:]=im*(1-alpha)+np.clip(color,0,1)*alpha
    def ell(cx,cy,rx,ry,c,soft=.014,sh=.08,rough=True):
        rr=((x-cx)/rx)**2+((y-cy)/ry)**2
        a=expit((1-rr+(edge if rough else 0))/soft)
        shading=sh*(np.sqrt(np.maximum(1-rr,0))-.5)-.04*(x-cx)
        blend(a,c,shading)
    def triangle(pts,c):
        p=np.array(pts)
        vals=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            vals.append((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))
        vv=np.stack(vals)
        inside=np.maximum(np.min(vv,axis=0),np.min(-vv,axis=0))
        blend(expit((inside+edge*.12)/.005),c,.03*normnoise(4,4))
    rx=.43 if ft in ['cat','small','flat'] else .46
    ry=.49 if ft=='flat' else (.53 if ft=='cat' else .57)
    if et in ['up','large']:
        top=-.88 if et=='large' else -.72
        wid=.19 if et=='large' else .16
        for side in [-1,1]:
            ec=coat*.64 if mark in ['point','mask','tan'] else coat
            triangle([(side*.15,-.28),(side*(rx+.03),-.27),(side*(rx-wid*.35),top)],ec)
            triangle([(side*.22,-.32),(side*(rx-.025),-.33),(side*(rx-wid*.35),top+.12)],ec*.7+np.array([.12,.065,.055]))
    else:
        for side in [-1,1]:
            ell(side*.42,-.02 if et=='long' else -.18,.20 if et=='long' else .18,
                .53 if et=='long' else .27,coat*(.62 if mark in ['mask','point','speckle'] else .86))
    ell(0,.91,.53,.57,coat,sh=.13)
    rr=(x/rx)**2+((y-.04)/ry)**2
    facecol=coat[:,None,None]+texture[None]+(.11*np.sqrt(np.maximum(1-rr,0))-.06-.055*x)[None]
    if mark=='point':
        mask=np.exp(-((x/.34)**2+((y-.06)/.35)**2)*1.3)
        facecol=facecol*(1-.80*mask[None])+np.array([.19,.14,.105])[:,None,None]*(.80*mask[None])
    elif mark in ['spots','speckle']:
        spots=normnoise(.65,.65)
        m=expit((spots-(1.15 if mark=='speckle' else .65))*9)
        if mark=='spots': m*=.7
        facecol=facecol*(1-.65*m[None])
    elif mark=='patch':
        m=expit((normnoise(7,7)-.3)*10)
        facecol=facecol*(1-.65*m[None])
    elif mark=='wrinkle':
        wr=.018*np.sin(45*y+2*np.sin(7*x))*np.exp(-((y+.18)/.23)**2)
        facecol+=wr[None]
    elif mark=='tan':
        for side in [-1,1]:
            patch=np.exp(-(((x-side*.20)/.12)**2+((y+.08)/.075)**2)*2)
            facecol=facecol*(1-patch[None])+muzzle[:,None,None]*patch[None]
    blend(expit((1-rr+edge)/.018),facecol)
    # Distinct muzzle geometry, eyes, nose and mouth.
    my=.29 if ft in ['cat','flat'] else .35
    mrx=.20 if ft=='cat' else (.25 if ft=='flat' else .24)
    mry=.15 if ft=='cat' else (.19 if ft=='flat' else .24)
    if mark=='mask': ell(0,my-.025,mrx*1.25,mry*1.20,muzzle*.70,sh=.035)
    if ft=='cat':
        for side in [-1,1]: ell(side*.075,my,.115,.115,muzzle,sh=.06)
    else: ell(0,my,mrx,mry,muzzle,sh=.07)
    ey=-.075 if ft=='cat' else -.04
    ex=.205 if ft=='cat' else .195
    for side in [-1,1]:
        erx=.086 if ft in ['cat','small','flat'] else .07
        ery=.047 if ft=='cat' else .055
        ell(side*ex,ey,erx*1.12,ery*1.20,[.065,.055,.047],soft=.08,sh=0,rough=False)
        iris=([.28,.46,.59] if j==0 else [.48,.48,.23]) if ft=='cat' else [.22,.16,.095]
        ell(side*ex,ey,erx*.81,ery*.83,iris,soft=.09,sh=0,rough=False)
        ell(side*ex,ey,.021 if ft=='cat' else erx*.56,ery*.76,[.015,.016,.015],soft=.13,sh=0,rough=False)
        ell(side*ex-.017,ey-.015,.011,.009,[.85,.86,.83],soft=.2,sh=0,rough=False)
    ny=my-.025 if ft=='cat' else my-.06
    nc=[.28,.16,.15] if ft=='cat' and mark not in ['point'] else [.035,.032,.030]
    ell(0,ny,.056 if ft=='cat' else .092,.038 if ft=='cat' else .063,nc,sh=.015,rough=False)
    ell(-.018,ny-.022,.020,.009,np.array(nc)+.11,sh=0,rough=False)
    mouth=np.exp(-((y-(my+.10+.10*(x/.22)**2))/.010)**2)*(np.abs(x)<mrx*.85)
    blend(mouth*.75,[.065,.055,.05],0)
    if ft=='cat':
        for side in [-1,1]:
            for k in range(3):
                line=my+.025+k*.035+(x-side*.11)*side*(k-1)*.20
                a=np.exp(-((y-line)/.004)**2)*(side*x>.11)*(side*x<.56)
                blend(a*.35,[.85,.82,.76],0)
    # Fixed random illumination and small camera blur/rotation.
    im=np.clip(im*(1+rng.uniform(-.13,.13)*x[None])+rng.uniform(-.025,.025),0,1)
    im=rotate(im,rng.uniform(-12,12),axes=(1,2),reshape=False,mode='nearest',order=1)
    im=gaussian_filter(im,(0,rng.uniform(.15,.55),rng.uniform(.15,.55)))
    imgs.append((im*4-2).astype(np.float32)); labels.append(j)
imgs=np.stack(imgs)
np.save('/work/portraits.npy',imgs)
np.save('/work/portrait_labels.npy',np.array(labels))
for j in range(16): np.save(f'/work/portrait_{j}.npy',imgs[j*16:(j+1)*16])
print("Prepared 128 texture and 256 portrait inputs, all fixed before portrait evaluation.")
