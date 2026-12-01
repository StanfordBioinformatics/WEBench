# WHY: Create fixed, procedural coat and portrait probes without using network behavior.
from pathlib import Path
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, rotate

N=160
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(rng,s):
    a=gaussian_filter(rng.normal(size=(N,N)),s)
    return a/(a.std()+1e-9)

def ellipse(cx,cy,rx,ry):
    return ((xx-cx)/rx)**2+((yy-cy)/ry)**2

def triangle(a,b,c):
    def cross(p,q):
        return (xx-p[0])*(q[1]-p[1])-(yy-p[1])*(q[0]-p[0])
    v1=cross(a,b);v2=cross(b,c);v3=cross(c,a)
    return ((v1>=0)&(v2>=0)&(v3>=0))|((v1<=0)&(v2<=0)&(v3<=0))

def stroke(img,a,b,width,color,alpha=1):
    dx=b[0]-a[0];dy=b[1]-a[1]
    t=np.clip(((xx-a[0])*dx+(yy-a[1])*dy)/(dx*dx+dy*dy+1e-9),0,1)
    d=np.hypot(xx-a[0]-t*dx,yy-a[1]-t*dy)
    m=np.clip((width-d)*N/2+.5,0,1)*alpha
    img[:]=img*(1-m[...,None])+np.array(color)*m[...,None]

def coat(j,rng,variant):
    fine=noise(rng,.45); small=noise(rng,1.2); broad=noise(rng,7)
    palette={
      0:[[.65,.40,.19],[.59,.35,.18],[.74,.49,.29],[.55,.40,.29]],
      3:[[.67,.50,.30],[.69,.56,.39],[.58,.48,.35],[.74,.64,.47]],
      5:[[.60,.60,.57],[.65,.65,.62],[.49,.50,.49],[.64,.56,.43]],
      6:[[.46,.40,.32],[.59,.56,.50],[.37,.34,.30],[.65,.47,.29]],
      1:[[.87,.86,.81],[.91,.89,.84],[.81,.80,.77],[.87,.84,.77]],
      2:[[.57,.40,.29],[.47,.49,.50],[.69,.50,.34],[.76,.73,.66]],
      4:[[.63,.39,.21],[.64,.43,.27],[.54,.37,.25],[.59,.38,.22]],
      7:[[.14,.14,.13],[.34,.36,.37],[.24,.21,.17],[.39,.29,.21]]}
    base=np.array(palette[j][variant%4])*rng.uniform(.88,1.12)
    tex=.035*fine+.025*small+.028*broad
    if j in (0,3,5,6):
        tex+=.025*noise(rng,.7)
    out=base[None,None,:]*(1+tex[...,None]*2)
    if j in (3,5):
        dark=np.zeros((N,N))
        spacing=[.12,.17,.23,.29][(variant//2)%4]
        for sy in np.arange(-1.1,1.2,spacing):
            for sx in np.arange(-1.1,1.2,spacing*1.2):
                cx=sx+rng.uniform(-.05,.05);cy=sy+rng.uniform(-.06,.06)
                rx=spacing*rng.uniform(.15,.33);ry=rx*rng.uniform(.7,1.6)
                d=((xx-cx)/rx)**2+((yy-cy)/ry)**2
                if j==3:
                    spot=np.exp(-((np.sqrt(d)-.75)/.34)**2)
                    spot*=.6+.4*np.sin(np.arctan2(yy-cy,xx-cx)*3+rng.uniform(0,6))**2
                else:
                    spot=np.exp(-d*1.4)
                dark=np.maximum(dark,spot)
        out*=1-(.60 if j==3 else .68)*dark[...,None]
    if j==6:
        stripe=np.maximum(0,np.cos(24*xx+3*np.sin(9*yy)+1.3*broad))**4
        out*=1-.54*stripe[...,None]
        out+=.035*noise(rng,1)[...,None]
    if j==0:
        out*=1-.16*np.exp(-(xx/.33)**2)[...,None]
    if j==1:
        patch=ellipse(rng.choice([-.36,.36]),-.35,.29,.34)<1+.16*broad
        if variant%4!=2:
            patchcolor=np.array([[.35,.23,.15],[.16,.15,.13],[.56,.35,.18],[.25,.20,.17]][variant%4])
            out[patch]=patchcolor*(1+tex[patch,None]*2)
    if j in (2,4,7):
        chest=(ellipse(0,.76,.25,.55)<1+.17*broad)
        if j!=7 or variant%4!=0:
            out[chest]=np.array([.85,.83,.77])*(1+tex[chest,None])
        if j==2 and variant%4 in (0,3):
            blaze=(np.abs(xx+.04*np.sin(yy*6))<.065)&(yy<.15)
            out[blaze]=np.array([.86,.84,.79])*(1+tex[blaze,None])
        if (j in (4,7)) and variant%4==3:
            brindle=np.maximum(np.sin(40*xx+8*yy+2*broad),0)**3
            out*=1-.5*brindle[...,None]
    return np.clip(out,0,1)

def background(rng,variant):
    b=noise(rng,14)
    if variant%3==0:
        top=np.array([.46,.55,.36]);bot=np.array([.28,.36,.18])
    elif variant%3==1:
        top=np.array([.61,.57,.50]);bot=np.array([.39,.29,.22])
    else:
        top=np.array([.48,.51,.55]);bot=np.array([.57,.53,.46])
    t=(yy+1)/2
    out=top[None,None,:]*(1-t[...,None])+bot[None,None,:]*t[...,None]
    out+=.07*b[...,None]+.015*noise(rng,1.7)[...,None]
    return np.clip(out,0,1)

def render(j,variant,kind):
    rng=np.random.default_rng(182731+variant*9281+kind*32971)
    fur=coat(j,rng,variant)
    bg=background(rng,variant)
    cat=j in (0,3,5,6)
    if kind==0:
        # Texture patch in a neutral scene, independent of portrait geometry.
        mask=ellipse(0,0,.82,.94)<1+.025*noise(rng,2)
        shade=.65+.35*np.sqrt(np.clip(1-ellipse(0,0,1.1,1.3),0,1))
        bg[mask]=(fur*shade[...,None])[mask]
        img=bg
    else:
        img=bg
        shag=.035 if j==6 else .009
        edge=noise(rng,.7)
        body=ellipse(0,.68,.57 if cat else .69,.77)
        mask=body<1+shag*edge
        shade=.62+.35*np.sqrt(np.clip(1-body,0,1))+.09*(-xx)
        img[mask]=(fur*shade[...,None])[mask]
        if cat:
            rx=.40 if j!=6 else .46;ry=.38 if j!=6 else .43
            tips=[(-.35,-.94),(.35,-.94)]
            for side in [-1,1]:
                ear=triangle((side*.15,-.42),(side*.44,-.42),(side*.35,-.94))
                img[ear]=fur[ear]*.8
                inner=triangle((side*.20,-.48),(side*.37,-.48),(side*.35,-.85))
                col=np.array([.48,.32,.27]) if j in (0,3) else np.array([.44,.37,.35])
                img[inner]=col+.025*edge[inner,None]
        else:
            rx={1:.49,2:.44,4:.43,7:.47}[j];ry={1:.39,2:.39,4:.43,7:.36}[j]
            for side in [-1,1]:
                if j in (1,4):
                    ear=triangle((side*.24,-.57),(side*.56,-.48),(side*.43,-.06))
                else:
                    ear=triangle((side*.25,-.48),(side*.45,-.76),(side*.50,-.30))
                img[ear]=fur[ear]*(.58 if j==4 else .76)
                stroke(img,(side*.32,-.51),(side*.45,-.35),.008,[.12,.10,.08],.65)
        head=ellipse(0,-.22,rx,ry)
        mask=head<1+shag*edge
        nx=xx/rx;ny=(yy+.22)/ry;nz=np.sqrt(np.clip(1-head,0,1))
        shade=np.clip(.60+.31*nz-.13*nx-.13*ny,.34,1.1)
        img[mask]=(fur*shade[...,None])[mask]
        # Tabby forehead markings, also present on spotted cats.
        if j in (3,5,6):
            for sx in [-.20,-.09,.09,.20]:
                stroke(img,(sx*.7,-.54),(sx,-.34),.012,[.13,.11,.09],.65)
        if cat:
            ey=.24
            muzzlecolor=np.array([.73,.66,.54]) if j in (0,3,6) else np.array([.75,.75,.70])
            for side in [-1,1]:
                m=ellipse(side*.075,.045,.105,.072)<1
                img[m]=muzzlecolor+.015*edge[m,None]
            nose=triangle((-.055,-.027),(.055,-.027),(0,.025))
            img[nose]=[.27,.16,.15]
            stroke(img,(0,.024),(0,.075),.006,[.13,.10,.09])
            stroke(img,(0,.075),(-.055,.094),.005,[.13,.10,.09])
            stroke(img,(0,.075),(.055,.094),.005,[.13,.10,.09])
            for side in [-1,1]:
                ex=side*.175
                rim=ellipse(ex,-ey,.095,.053)<1
                img[rim]=[.09,.08,.065]
                eye=ellipse(ex,-ey,.079,.036)<1
                ec=np.array([.48,.52,.25]) if variant%2 else np.array([.60,.53,.24])
                img[eye]=ec
                pupil=ellipse(ex,-ey,.012 if variant%3 else .024,.036)<1
                img[pupil]=[.025,.029,.022]
                glint=ellipse(ex-.016,-ey-.013,.010,.010)<1
                img[glint]=[.92,.93,.84]
                for k in range(3):
                    stroke(img,(side*.10,.06+k*.018),(side*(.39+.04*k),.01+.075*k),.0028,[.76,.74,.65],.6)
        else:
            muzzle=ellipse(0,.035,.235 if j in (1,4) else .19,.18)<1
            if j==4:
                mc=np.array([.12,.105,.09])
            elif j==1 or (j==2 and variant%4 in (0,3)):
                mc=np.array([.80,.77,.70])
            else:
                mc=np.array([.34,.32,.29]) if j==2 else np.array([.20,.19,.17])
            img[muzzle]=mc*(.82+.12*edge[muzzle,None])
            for side in [-1,1]:
                ex=side*.205
                socket=ellipse(ex,-.26,.083,.067)<1
                img[socket]*=.64
                eye=ellipse(ex,-.26,.046,.034)<1
                img[eye]=[.17,.12,.072]
                pupil=ellipse(ex,-.26,.023,.028)<1
                img[pupil]=[.022,.021,.019]
                glint=ellipse(ex-.010,-.274,.009,.008)<1
                img[glint]=[.84,.84,.78]
            nose=ellipse(0,-.015,.104,.066)<1
            img[nose]=np.array([.065,.061,.055])+.01*edge[nose,None]
            for side in [-1,1]:
                nostril=ellipse(side*.058,-.005,.021,.012)<1
                img[nostril]=[.012,.011,.01]
            stroke(img,(0,.045),(0,.11),.010,[.07,.06,.05])
            for side in [-1,1]:
                stroke(img,(0,.11),(side*.12,.13),.009,[.07,.06,.05])
                stroke(img,(side*.12,.13),(side*.17,.10),.006,[.08,.07,.06])
            if j==4 and variant%2:
                chin=ellipse(0,.17,.13,.045)<1
                img[chin]=[.72,.69,.62]
        img=rotate(img,rng.uniform(-11,11),reshape=False,order=1,mode="nearest")
    img=gaussian_filter(np.clip(img,0,1),[rng.uniform(.25,.75),rng.uniform(.25,.75),0])
    img=zoom(img,(64/N,64/N,1),order=1)
    img=np.clip(img*rng.uniform(.88,1.12)+rng.uniform(-.035,.035),0,1)
    return ((img.transpose(2,0,1)-.5)/.25).astype(np.float32)

def build():
    batches=[]; metadata=[]
    for kind,count in [(0,8),(1,24)]:
        for v0 in range(0,count,2):
            X=[];meta=[]
            for v in [v0,v0+1]:
                for j in range(8):
                    X.append(render(j,v,kind));meta.append([kind,v,j])
            batches.append(np.stack(X))
            metadata.append(meta)
    for i,X in enumerate(batches):
        np.save(f"/work/probes_{i:02d}.npy",X)
    np.save("/work/probe_metadata.npy",np.array(metadata))
if __name__=="__main__":
    build()
'''
Path("/work/procedural_probes.py").write_text(code)
exec(compile(code,"procedural_probes.py","exec"),{"__name__":"__main__"})
print("Saved 16 fixed batches: four coat batches and twelve portrait batches.")
a=np.load("/work/probes_04.npy")[0]
lum=((a*.25+.5)*np.array([.3,.59,.11])[:,None,None]).sum(axis=0)
ramp=np.array(list(" .:-=+*#%@"))
print("\n".join("".join(ramp[np.clip((r*9).astype(int),0,9)]) for r in lum[::2,::2]))
