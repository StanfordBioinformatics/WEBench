# WHY: Construct a fixed varied set of synthetic portrait-like images from geometry and noise alone for an independent EXECUTE margin check.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
rng=np.random.default_rng(91873)
n=96
Y,X=np.mgrid[0:n,0:n]*(2./n)-1
def sig(a):return 1/(1+np.exp(-np.clip(a,-30,30)))
def noise(s):
    a=gaussian_filter(rng.standard_normal((n,n)),s)
    return (a-a.mean())/(a.std()+.00001)
def unit(x):return x/(np.linalg.norm(x)+1e-6)
def smooth_poly(X,Y,points,blur=.027):
    # intersection of interior half planes of a convex polygon
    area=sum(x*v-u*y for (x,y),(u,v) in zip(points,points[1:]+points[:1]))
    ds=[]
    for (x,y),(u,v) in zip(points,points[1:]+points[:1]):
        ds.append(np.sign(area)*((u-x)*(Y-y)-(v-y)*(X-x))/(np.hypot(v-y,u-x)+1e-4))
    return sig(np.minimum.reduce(ds)/blur)
def ellipse(x,y,wx,wy,p=2):
    return (np.abs(x/wx)**p+np.abs(y/wy)**p)**(1./p)
def rgb(a):return np.asarray(a).reshape(3,1,1)
def paint(bg,col,alpha):
    return bg*(1-alpha)+col*alpha
def render(mode,coat):
    # mode varies head/ear proportions; coat varies independently within broad palettes
    shag=mode in [2,3]
    cat=mode==4
    fgcols=[[.94,.92,.87],[.75,.53,.31],[.65,.42,.25],[.85,.78,.64],[.26,.22,.18],
            [.085,.075,.07],[.51,.52,.54],[.87,.71,.57]]
    fg=rgb(np.clip(np.array(fgcols[coat])+rng.normal(0,.03,3),.025,.97))
    bgcol=rgb(rng.choice([[.42,.48,.26],[.48,.41,.35],[.65,.6,.53],[.37,.38,.4],[.72,.74,.69],[.23,.32,.17]]))
    bg=bgcol + (.075*noise(8)+.045*noise(2.2)+.035*noise(.4))
    a=rng.uniform(-.22,.22); dx,dy=rng.uniform(-.18,.18,2); size=rng.uniform(.5,.88)
    x=((X-dx)*np.cos(a)+(Y-dy)*np.sin(a))/size
    y=((Y-dy)*np.cos(a)-(X-dx)*np.sin(a))/size
    fur=(.09*noise((1.4,.6))+.055*noise(.3)+.09*noise(2.5))
    long=(.105*noise((4,.7))+.06*noise((2,1.3))) if shag else (.055*noise((.8,.4)))
    # shoulder/chest
    z=ellipse(x*.95,y-1.57,1.29,.98)
    bg=paint(bg,fg*(.84+.15*noise(4)+fur+long),sig((1-z)*32))
    # ears, offset tips independently
    for sn in [-1,1]:
        if mode in [1,2,4]:
            pts=[(sn*.48,-.43),(sn*(1.+rng.uniform(-.10,.10)),-1.38+rng.uniform(-.17,.13)),(sn*.94,-.05)]
            ear=smooth_poly(x,y,pts)
            inner=smooth_poly(x,y,[(sn*.59,-.43),(sn*.96,-1.22),(sn*.87,-.31)])
            bg=paint(bg,fg*(.88+fur+long),ear)
            bg=paint(bg, (fg*.5+rgb([.28,.15,.15]))*(.82+fur),inner*.85)
        else:
            ex=x-sn*.89; ey=y+.18
            er=ellipse(ex-sn*.22*ey,ey,.38,.64)
            bg=paint(bg,fg*(.57+.14*ex*sn+fur+long),sig((1-er)*33))
    wide=[1.02,.94,1.0,.97,1.03][mode]
    height=[.99,1.03,1.0,1.09,.89][mode]
    taper=(1-.15*np.maximum(y,0)) if not cat else (1-.21*np.maximum(y,0))
    u=x/(wide*np.maximum(.65,taper)); v=y/height
    R=ellipse(u,v,1,1,2.3 if mode==0 else 2)
    wiggle=(.055*noise(1.3)+.045*noise((3,.6))) if shag else .015*noise(.8)
    alpha=sig((1-R+wiggle)*(24 if shag else 45))
    light=.60+.36*np.sqrt(np.maximum(0,1-np.minimum(R,1)**2))-.13*u-.08*v
    head=fg*(light + fur*(.48 if not shag else .9)+long*(.8 if shag else .5))
    if coat==0 or coat==7 or (mode==3 and coat not in (5,6)):
        patch=sig((x*rng.choice([-1,1])+.35*noise(9)-.48)*12)
        patchcol=rgb(rng.choice([[.58,.37,.21],[.27,.23,.21],[.48,.48,.47],[.70,.58,.4]]))
        head=paint(head,patchcol*(light+fur+long),patch*rng.uniform(.55,.97))
    if mode<=1 and coat in (1,2,3,4,7):
        blaze=sig((.13+.09*noise(4)-np.abs(x-.03)+.06*y)*32)
        head=paint(head,rgb([.91,.90,.86])*(light+.6*fur),blaze*rng.uniform(.4,1))
    bg=paint(bg,head,alpha)
    # eyes: brow shadow, dark eyelid, iris, pupil, catchlight
    sep=rng.uniform(.39,.50); yle=-.22+rng.uniform(-.08,.04)
    for sn in [-1,1]:
        ex=x-sn*sep; ey=y-yle + sn*ex*(.12 if cat else .05)
        brow=np.exp(-.5*((ex/.27)**2+((ey+.015)/.21)**2))
        bg=paint(bg,bg*.34,brow*.9)
        z=ellipse(ex,ey,.163 if cat else .132,.092 if cat else .078)
        bg=paint(bg,rgb([.048,.042,.038])*(1+.5*fur),sig((1.16-z)*17))
        z2=ellipse(ex,ey,.103 if cat else .072,.077 if cat else .060)
        bg=paint(bg,rgb(rng.choice([[.48,.37,.15],[.39,.29,.16],[.52,.48,.26]])),sig((1-z2)*12))
        bg=paint(bg,rgb([.028,.024,.021]),sig((1-ellipse(ex,ey,.030 if cat else .047,.058))*13))
        bg=paint(bg,rgb([.90,.92,.87]),.90*sig((1-ellipse(ex+.021,ey+.027,.022,.018))*15))
    # muzzle and jowls
    yn=[.37,.46,.46,.51,.34][mode]+rng.uniform(-.055,.045)
    ww=[.51,.40,.47,.48,.41][mode]; hh=[.43,.36,.44,.44,.27][mode]
    snout=ellipse(x,y-yn,ww,hh,2.5 if mode==0 else 2)
    muzzle_col=fg.copy()
    if mode==0 and coat not in (0,5,6):muzzle_col=fg*rng.uniform(.23,.48)
    elif cat:muzzle_col=np.minimum(1.0,fg*1.15+.02)
    else:muzzle_col=np.minimum(1.0,fg*rng.uniform(.84,1.1)+.045)
    shade=.70+.25*np.exp(-((x+.10)/ww)**2-((y-yn+.10)/hh)**2)+.067*noise(2)
    bg=paint(bg,muzzle_col*(shade+fur+long),sig((1-snout+wiggle)*21))
    mouth=yn+.19+(0.025 if cat else .055)*np.cos(np.clip(x/ww,-1,1)*np.pi)
    line=np.exp(-((y-mouth)/(.018 if cat else .027))**2-(x/(ww*.74))**4)
    bg=paint(bg,rgb([.10,.083,.075]),line*.88)
    noseY=yn-.095 if not cat else yn-.14
    noseW=[.27,.21,.18,.18,.14][mode]
    nr=ellipse(x,y-noseY,noseW,np.maximum(.026,(.14 if mode==0 else .102)*(1-.23*np.abs(x)/noseW)),2.7)
    nc=rgb([.11,.093,.082] if not cat or coat in (4,5) else [.54,.34,.35])
    bg=paint(bg,nc*(1-.26*np.tanh((y-noseY)*16)+fur),sig((1-nr)*22))
    for sn in [-1,1]:
        nost=np.exp(-((x-sn*noseW*.58)/(.22*noseW))**2-((y-noseY)/.028)**2)
        bg=paint(bg,rgb([.03,.025,.023]),nost)
    phil=np.exp(-(x/.016)**2)*sig((y-noseY-.06)*70)*sig((mouth-y)*70)
    bg=paint(bg,nc*.66,phil*.77)
    # fine tonal variation, camera subsampling to task size
    bg=bg*rng.uniform(.82,1.12)*rgb(rng.uniform(.92,1.08,3))+rng.uniform(-.03,.04)
    coords=np.meshgrid(np.linspace(.25,n-1.25,64),np.linspace(.25,n-1.25,64),indexing='ij')
    im=np.stack([map_coordinates(gaussian_filter(p,.49),coords,order=1) for p in bg])
    return (4*(np.clip(im+rng.normal(0,.009,im.shape),0,1)-.5)).astype(np.float32)
# balanced crossings in randomized order, no network used
pairs=np.repeat(np.array([(i,j) for i in range(5) for j in range(8)]),6,axis=0)
rng.shuffle(pairs)
for i,s in enumerate(np.array_split(pairs,15)):
    np.save('/work/portrait_%02d.npy'%i,np.stack([render(int(a),int(b)) for a,b in s]))
print('Created 15 fixed sets x 16.')
