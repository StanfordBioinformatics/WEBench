# WHY: Build an independent, fixed anatomy-and-fur probe family from general breed knowledge.
# Rendering uses neither weights nor EXECUTE results; there is no behavioral optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def ell(x,y,cx,cy,rx,ry,ang=0):
    u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
    v=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)
    return np.sqrt((u/rx)**2+(v/ry)**2)
def triangle(x,y,p):
    d=[]
    for k in range(3):
        a=np.array(p[k]); b=np.array(p[(k+1)%3]); c=np.array(p[(k+2)%3])
        cr=np.cross(b-a,c-a)
        d.append(((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))*np.sign(cr)/np.linalg.norm(b-a))
    return np.clip(np.minimum.reduce(d)*100+.5,0,1)
def nfield(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-10)
def render(j,v):
    rng=np.random.default_rng(310000+997*v+71*j)
    cat=j in [0,3,4,7]
    long=j in [5,7]
    palettes={
        0:[[142,86,45],[160,98,50],[130,77,42],[127,111,92]],
        3:[[184,140,86],[173,129,75],[192,151,93],[166,164,150]],
        4:[[169,169,160],[155,156,151],[184,182,170],[134,127,111]],
        7:[[126,109,82],[154,138,110],[149,150,142],[110,99,81]],
        1:[[158,96,45],[174,115,60],[138,85,40],[165,110,64]],
        2:[[166,109,55],[154,97,44],[182,127,65],[150,99,55]],
        5:[[175,113,51],[184,127,62],[36,32,29],[111,65,33]],
        6:[[223,221,209],[217,214,199],[209,208,199],[225,220,208]]
    }
    c=np.array(palettes[j][v%4])/255
    z=nfield(rng,.5); z2=nfield(rng,2.5); z8=nfield(rng,8)
    hair=nfield(rng,(6.5 if long else 1.5,.38))
    coord_y=np.arange(N)[:,None]+np.zeros((N,N))
    coord_x=np.arange(N)[None,:]+(2.8 if long else .6)*np.sin(5*Y+1.2*z8)
    hair=map_coordinates(hair,[coord_y,coord_x],order=1,mode="reflect")
    bg=np.array([[.60,.57,.51],[.25,.34,.20],[.40,.32,.27],[.69,.70,.68]])[(v//4)%4]
    im=np.clip(bg+z8[...,None]*.065+z2[...,None]*.009,0,1)
    zoomfac=[.91,1.0,1.08,1.15][v//8]
    x=(X-rng.uniform(-.055,.055))/zoomfac
    y=(Y-rng.uniform(-.045,.055))/zoomfac
    if v%2: x=-x
    turn=[-.11,-.035,.035,.11][(v//2)%4]
    x=x+turn*(y+.2)
    def paint(m,color,shade=1):
        nonlocal im
        col=np.asarray(color)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3))
        if np.ndim(shade): col=col*shade[...,None]
        else: col=col*shade
        a=np.clip(m,0,1)[...,None]
        im=im*(1-a)+np.clip(col,0,1)*a
    def mask(d,shag=False):
        return np.clip((1-d)*38+.5+(hair*.75+z2*.22 if shag else z*.025),0,1)
    def tex(x,y,part):
        t=np.ones((N,N,3))*c
        # Shaded strands rather than flat-color regions.
        t+=((.054 if long else .024)*hair+.012*z+.020*z2)[...,None]
        if j in [3,4]:
            pat=np.zeros((N,N))
            for k in range(65):
                a,b=rng.uniform(-1,1,2)
                r=rng.uniform(.028,.075)
                d=ell(x,y,a,b,r,r*rng.uniform(.65,1.2))
                p=np.exp(-((d-.8)/.35)**2) if j==3 else np.exp(-d*d*1.6)
                pat=np.maximum(pat,p)
            t*=1-(.58*pat)[...,None]
        if j==7:
            # Broad black tabby bands, irregularly broken by long fur.
            phase=17*x+3*np.sin(7*y)+.7*z2
            pat=(.5+.5*np.cos(phase))**6
            t*=1-(.45*pat)[...,None]
        if j==0:
            t*=1-(.13*np.maximum(hair,0)+.10*np.exp(-(x/.16)**2))[...,None]
        if j==6:
            fleck=np.clip((z2-.65)*1.2,0,.9)
            t*=1-fleck[...,None]
        if cat and j!=0 and part=="face":
            # Forehead M and cheek tabby stripes.
            stripe=np.exp(-((np.abs(x)-(.10+.20*np.abs(y+.25)))/.035)**2)*(y<-.15)
            stripe+=np.exp(-((np.abs(x)-(.28+.16*np.sin(17*y)))/.027)**2)*(y>-.10)
            t*=1-np.clip(.42*stripe,0,.65)[...,None]
        return np.clip(t,.015,.98)

    # Shoulder coat and, for the long-haired cat, an ample ruff.
    body=ell(x,y,0,.94,.80 if j!=7 else .98,.85)
    bodytex=tex(x,y,"body")
    if j in [1,2,6]:
        white=np.exp(-(x/.46)**4-((y-.75)/.9)**4)
        bodytex=bodytex*(1-white[...,None])+np.array([.86,.84,.78])*white[...,None]
    if j==7:
        bib=np.exp(-(x/.43)**4-((y-.72)/.60)**4)
        bodytex=bodytex*(1-.65*bib[...,None])+np.array([.81,.79,.72])*.65*bib[...,None]
    paint(mask(body,long),bodytex,.69+.31*np.sqrt(np.clip(1-body*body,0,1)))
    if cat:
        hw={0:.37,3:.43,4:.40,7:.53}[j]
        hh={0:.46,3:.46,4:.45,7:.55}[j]
        top={0:-.98,3:-.85,4:-.91,7:-1.02}[j]
        for s in [-1,1]:
            em=triangle(x,y,[(s*.15,-.40),(s*(hw+.04),-.30),(s*(hw-.04),top)])
            paint(em,tex(x,y,"ear"),.78)
            inn=triangle(x,y,[(s*.25,-.43),(s*(hw-.005),-.40),(s*(hw-.055),top+.12)])
            paint(inn,np.array([.43,.31,.27])+.035*hair[...,None],.8)
            if j==7:
                for k in range(5):
                    line=np.exp(-((x-s*(hw-.04)-.05*s*(y-top)-.009*k)/.005)**2)
                    paint(line*(y<top+.1)*(y>top-.08),c*.55)
        hd=ell(x,y,0,-.11,hw,hh)
        hf=tex(x,y,"face")
        # Pale lower cheeks, especially Maine Coon, retain black tabby markings.
        pale=np.exp(-(x/.40)**4-((y-.20)/.25)**4)*(.40 if j==7 else .12)
        hf=hf*(1-pale[...,None])+np.array([.76,.73,.65])*pale[...,None]
        paint(mask(hd,j==7),hf,.66+.35*np.sqrt(np.clip(1-hd*hd,0,1))-.07*x)
        eye_x=.205 if j!=0 else .175
        eye_y=-.155 if j!=7 else -.19
        for s in [-1,1]:
            u=x-s*eye_x; vv=y-eye_y-.16*s*u
            outer=(u/.128)**2+(vv/.065)**2
            # Pale fur edging and black eyelid.
            paint(np.clip((1-outer)*8+.8,0,1),c*.65+np.array([.15,.15,.13]))
            paint(np.clip((1-(u/.115)**2-(vv/.052)**2)*8,0,1),np.array([.05,.045,.035]))
            inside=(u/.100)**2+(vv/.042)**2
            iris=np.array([.56,.59,.28]) if j in [0,4] else np.array([.63,.53,.21])
            paint(np.clip((1-inside)*10,0,1),iris*(.75+.25*np.cos(u*24))[...,None])
            paint(np.exp(-(u/.021)**4-(vv/.043)**4),np.array([.025,.026,.018]))
            paint(np.exp(-((u+.025)/.013)**2-((vv+.018)/.012)**2)*.95,np.array([.97,.97,.91]))
        my=.22 if j!=7 else .26
        for s in [-1,1]:
            md=ell(x,y,s*(.075 if j!=7 else .10),my,.115 if j!=7 else .16,.10 if j!=7 else .125)
            mc=np.array([.79,.76,.66]) if j==7 else np.clip(c*.47+.32,0,1)
            paint(mask(md),mc+.035*hair[...,None],.83+.14*np.sqrt(np.clip(1-md*md,0,1)))
        chin=ell(x,y,0,my+.105,.105 if j!=7 else .18,.065)
        paint(mask(chin),np.array([.78,.75,.67])+.04*hair[...,None],.84)
        nm=triangle(x,y,[(-.070,my-.085),(.070,my-.085),(0,my-.025)])
        paint(nm,np.array([.33,.21,.18]))
        paint(np.exp(-(x/.01)**2)*(y>my-.03)*(y<my+.04),np.array([.12,.10,.08]))
        for s in [-1,1]:
            for k in range(4):
                yl=my+.025+k*.027+(s*x-.10)*(.07+k*.14)
                m=np.exp(-((y-yl)/.0035)**2)*(s*x>.10)*(s*x<.60)
                paint(m*.50,np.array([.88,.86,.77]))
    else:
        hw={1:.40,2:.40,5:.37,6:.32}[j]
        eh={1:.71,2:.46,5:.70,6:.57}[j]
        ew={1:.19,2:.19,5:.25,6:.19}[j]
        for s in [-1,1]:
            ed=ell(x,y,s*(hw+.025),.04,ew,eh,s*.16)
            et=tex(x,y,"ear")*.72
            if j==6: et=np.array([.14,.12,.10])+.045*hair[...,None] if v%3 else np.array([.39,.26,.14])+.03*hair[...,None]
            # Lengthwise ear folds.
            fold=.78+.18*np.cos(22*(x-s*hw)+2*np.sin(4*y))
            paint(mask(ed,j in [5,6]),et,fold)
        hd=ell(x,y,0,-.20,hw,.47)
        hf=tex(x,y,"face")
        if j in [1,2]:
            white=np.exp(-(x/(.105 if j==1 else .072))**4)*np.clip((y+.68)/.38,0,1)
            hf=hf*(1-white[...,None])+np.array([.86,.83,.76])*white[...,None]
        if j==6:
            patch=np.exp(-((x+.20)/.18)**4-((y+.27)/.32)**4)
            hf=hf*(1-patch[...,None])+np.array([.17,.14,.11])*patch[...,None]
        paint(mask(hd,j==5),hf,.65+.36*np.sqrt(np.clip(1-hd*hd,0,1))-.06*x)
        for s in [-1,1]:
            ex=s*(.195 if j in [1,2] else .17); ey=-.22
            ed=ell(x,y,ex,ey,.094,.070)
            paint(mask(ed),np.array([.095,.072,.050]))
            paint(mask(ell(x,y,ex,ey,.055,.052)),np.array([.32,.20,.07]))
            paint(mask(ell(x,y,ex,ey,.033,.044)),np.array([.025,.023,.020]))
            paint(np.exp(-((x-ex+.019)/.013)**2-((y-ey+.019)/.012)**2)*.95,np.array([.96,.96,.91]))
            if j==1:
                crease=np.exp(-((y-ey-.075-.12*s*(x-ex))/.015)**2-((x-ex)/.12)**4)
                paint(crease*.7,np.array([.39,.25,.20]))
                wrinkle=np.exp(-((y-ey+.12+.20*(x-ex)**2)/.012)**2-((x-ex)/.15)**4)
                paint(wrinkle*.25,c*.35)
        # A substantial projecting muzzle, with two lip lobes.
        my=.24 if j!=6 else .29
        mc=np.array([.84,.81,.74]) if j in [1,2,6] else np.minimum(c*1.06+.015,.95)
        for s in [-1,1]:
            md=ell(x,y,s*.10,my,.19 if j==1 else .16,.22)
            paint(mask(md,j==5),mc+.035*hair[...,None],.67+.34*np.sqrt(np.clip(1-md*md,0,1)))
        nd=ell(x,y,0,my-.09,.14 if j==1 else .12,.096)
        paint(mask(nd),np.array([.055,.050,.043])+.009*z[...,None])
        paint(np.exp(-(x/.065)**2-((y-my+.14)/.024)**2)*.70,np.array([.31,.30,.27]))
        for s in [-1,1]:
            paint(np.exp(-((x-s*.073)/.024)**2-((y-my+.073)/.018)**2),np.array([.015,.015,.012]))
        paint(np.exp(-(x/.011)**2)*(y>my)*(y<my+.13),np.array([.13,.10,.08]))
        lip=np.exp(-((y-(my+.125+.30*np.abs(x)))/.014)**2)*(np.abs(x)<.23)
        paint(lip*.8,np.array([.16,.12,.095]))
        if v%4==1:
            td=ell(x,y,0,my+.27,.09,.13)
            paint(mask(td),np.array([.66,.35,.36])+.018*z[...,None],.88)
    im=np.clip(im*rng.uniform(.90,1.12)+rng.uniform(-.02,.02),0,1)
    im=gaussian_filter(im,(.55,.55,0))
    # Sample from the high-resolution rendering with antialiasing.
    from scipy.ndimage import zoom
    im=zoom(im,(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

p=Path("/work/fur_probes");p.mkdir(exist_ok=True)
for b in range(16):
    a=np.array([render(j,v) for v in [2*b,2*b+1] for j in range(8)])
    np.save(p/f"batch_{b:02d}.npy",a.reshape(16,-1))
print("Built 256 fixed fur-and-anatomy probes; no network evaluation.")
