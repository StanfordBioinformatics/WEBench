# WHY: Construct fixed synthetic visual probes, independent of network behavior, for later EXECUTE-only evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

script = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

def render(j, t):
    rng=np.random.default_rng(16004+t*101)
    n=128
    yy,xx=np.mgrid[:n,:n].astype(float)
    group=t//32
    scale=rng.uniform(*[(37,49),(28,38),(21,29)][group])
    cx=64+rng.uniform(-7,7)
    cy=rng.uniform(*[(65,77),(53,65),(43,55)][group])
    angle=rng.uniform(-.16,.16)
    X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/scale
    Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/scale
    X=X*rng.uniform(.94,1.06)
    Y=Y*rng.uniform(.94,1.06)

    def field(sigma):
        z=gaussian_filter(rng.normal(size=(n,n)),sigma)
        return z/(z.std()+1e-9)
    fine=field(.65)
    mid=field(2.3)
    broad=field(9)
    strands=field((2.2,.55))
    theta=np.arctan2(Y,X)
    radial=np.sqrt(X*X+Y*Y)
    fringe=sum(rng.uniform(.004,.012)*np.sin(k*theta+rng.uniform(0,6.3))
               for k in [11,17,29,43,67])
    bgcolors=np.array([[.45,.48,.40],[.54,.47,.39],[.62,.63,.62],
                       [.30,.38,.25],[.73,.67,.58],[.34,.34,.37]])
    bg=bgcolors[t%len(bgcolors)]+rng.normal(0,.035,3)
    image=np.broadcast_to(bg,(n,n,3)).copy()
    image+=(.043*broad+.025*mid+.013*fine)[...,None]
    if t%3==0:
        image+=((.025*np.sin(xx/rng.uniform(8,18))+
                 .02*np.cos(yy/rng.uniform(7,16)))[...,None])
    light=np.clip(1-.11*X-.10*Y,.65,1.3)
    white=np.clip(np.array([.87,.85,.79])+rng.normal(0,.025,3),.62,.98)
    cream=np.clip(np.array([.75,.69,.56])+rng.normal(0,.035,3),.40,.95)
    dark=np.array([.18,.13,.105])+rng.uniform(-.045,.05)
    if t%7==0: dark=np.array([.30,.29,.29])+rng.uniform(-.035,.04)
    tan=np.array([.62,.40,.20])+rng.uniform(-.10,.12)
    black=np.array([.075,.068,.063])+rng.uniform(-.015,.025)
    cat=j in [0,3,5,6]
    furry=j in [0,2,3,4,5,7]
    coat=white.copy()
    if j in [0,5,6]: coat=cream*.25+white*.75
    if j==1:
        coat=[tan,white,np.array([.38,.23,.14]),black][t%8 if t%8<4 else 0].copy()
    if j==2: coat=white.copy()
    if j==3:
        coat=[white,white,np.array([.58,.57,.55]),tan,white,
              np.array([.30,.29,.29]),np.array([.69,.57,.42]),white][t%8].copy()
    if j==4:
        coat=[tan*1.15,tan*1.1,tan,tan*1.2,white,
              np.array([.68,.58,.43]),tan*1.15,np.array([.29,.22,.17])][t%8].copy()
    if j==7: coat=tan.copy()

    def ell(x,y,rx,ry,soft=.035,fuzz=0):
        r=np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2)
        return np.clip((1+fuzz*fringe-r)/soft+.5,0,1)

    def triangle(points, soft=.018):
        p=np.array(points,float)
        masks=[]
        center=p.mean(axis=0)
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            d=b-a
            v=d[0]*(Y-a[1])-d[1]*(X-a[0])
            c=d[0]*(center[1]-a[1])-d[1]*(center[0]-a[0])
            v*=np.sign(c)/(np.linalg.norm(d)+1e-9)
            masks.append(np.clip(v/soft+.5,0,1))
        return np.minimum.reduce(masks)

    def paint(mask,color,texture=.035,shade=True):
        nonlocal image
        a=np.asarray(color)
        if a.shape==(3,): a=np.broadcast_to(a,(n,n,3))
        a=a.copy()
        tex=(.4*fine+.3*mid+.7*strands) if furry else (.6*fine+.4*mid)
        if furry: tex+=.3*np.sin(theta*105+radial*7+mid)
        a+=texture*tex[...,None]
        if shade: a*=light[...,None]
        image=image*(1-mask[...,None])+a*mask[...,None]

    # Seated body, forelegs, chest, and ears are layered behind the face.
    bodycolor=coat if j!=7 else np.array([.20,.21,.22])
    if j==6: bodycolor=cream
    brx=1.03 if furry else .77
    paint(ell(0,1.64,brx,1.65,.05,1 if furry else .15),bodycolor,.045)
    for s in [-1,1]:
        paw=white if j in [0,5,2] else (tan if j==7 else coat)
        paint(ell(s*.40,2.65,.27,.83,.04,.5 if furry else 0),paw,.035)
    if j in [0,2,4,5]:
        paint(ell(0,1.15,.85,1.03,.06,1.7),white if j!=4 else coat*1.1,.055)

    for s in [-1,1]:
        if j==2:
            paint(ell(s*.91,-.10,.35,.97,.055,2),black,.027)
        else:
            ex,ey,base=(.82,-1.35,1.03)
            if j==1: ex,ey,base=1.13,-1.63,1.21
            if j==4: ex,ey,base=.73,-1.18,.98
            if j==3: ex,ey,base=.76,-1.15,.98
            if j==6: ex,ey,base=.92,-1.55,1.10
            if j==7: ex,ey,base=.81,-1.49,1.03
            points=[(s*.42,-.53),(s*ex,ey),(s*base,-.29)]
            earcol=dark if j in [0,5,6] else (tan*.7 if j==7 else coat*.80)
            paint(triangle(points,.035 if furry else .018),earcol,.025)
            points2=[(s*.58,-.59),(s*ex,ey+.20),(s*(base-.13),-.45)]
            inner=np.array([.43,.28,.24]) if j not in [0,5,6] else dark*.67
            paint(triangle(points2,.035),inner,.020)

    # Face outline and coat markings.
    rx,ry=1.0,.94
    if j==6: rx,ry=.78,.98
    if j==1: rx,ry=.87,.92
    if j==2: rx,ry=.91,.80
    if j==3: rx,ry=1.04,.91
    if j==4: rx,ry=1.02,.91
    if j==7: rx,ry=.87,1.00
    face=ell(0,0,rx,ry,.04,1.3 if furry else .08)
    facecolor=np.broadcast_to(coat,(n,n,3)).copy()
    if j in [0,5,6]:
        mask=ell(0,.10,.83 if j!=6 else .91,.86,.25)
        if j==0: mask*=.92
        facecolor=facecolor*(1-mask[...,None])+dark*mask[...,None]
        if j==5 and t%4!=0:
            width=np.clip((Y+.50)*.69,.01,.80)
            blaze=np.clip((width-np.abs(X))/.07+.5,0,1)*np.clip((Y+.53)/.12,0,1)
            facecolor=facecolor*(1-blaze[...,None])+white*blaze[...,None]
    if j==2:
        patches=1-np.clip((.24+.20*np.maximum(Y,0)-np.abs(X))/.055+.5,0,1)
        patches*=np.clip((.72-Y)/.2,0,1)
        facecolor=white*(1-patches[...,None])+black*patches[...,None]
    if j==7:
        cap=ell(0,-.73,.65,.48,.21)
        facecolor=facecolor*(1-cap[...,None])+np.array([.27,.26,.24])*cap[...,None]
    if j==4 and t%4==1:
        sable=np.clip((-Y-.05)/1.3,0,.6)
        facecolor*=1-sable[...,None]
    if j==1 and t%5==0:
        blaze=np.clip((.14-np.abs(X))/.05+.5,0,1)
        facecolor=facecolor*(1-blaze[...,None])+white*blaze[...,None]
    paint(face,facecolor,.045 if furry else .024)

    # Soft brow and muzzle modelling.
    for s in [-1,1]:
        shadow=ell(s*.43,-.05,.34,.25,.24)*face*.22
        paint(shadow,facecolor*.55,.015)
    if not cat:
        muzzlecol=white*.85 if j in [1,2] else coat*1.10
        if j==7: muzzlecol=tan*1.12
        muzzle=ell(0,.42 if j!=2 else .31,.48,.35,.16)*face*.90
        paint(muzzle,muzzlecol,.025)
    elif j in [0,5,6]:
        for s in [-1,1]:
            paint(ell(s*.16,.45,.24,.19,.15)*face*.24,facecolor*1.15,.02)

    # Eyes, including irises, pupils, eyelid edges, and small catchlights.
    for s in [-1,1]:
        ex=s*(.43+rng.uniform(-.025,.025))
        ey=-.13+rng.uniform(-.025,.025)
        ew,eh=(.225,.135) if cat else (.155,.165)
        if j in [1,2]: ew,eh=.195,.20
        if j==4: ew,eh=.135,.135
        if j==3: ew,eh=.225,.185
        paint(ell(ex,ey,ew*1.12,eh*1.13,.05),black*.55,0)
        iris=(np.array([.27,.49,.65]) if j in [0,5,6]
              else np.array([.56,.39,.15]) if j==3
              else np.array([.18,.115,.065]))
        irismask=ell(ex,ey,ew*.88,eh*.87,.05)
        irisfield=np.broadcast_to(iris,(n,n,3)).copy()
        irisfield*=np.clip(1+.20*(Y-ey)/eh,.7,1.3)[...,None]
        paint(irismask,irisfield,.009,False)
        prx=.040 if cat else ew*.60
        paint(ell(ex,ey,prx,eh*.82,.06),np.array([.012,.014,.014]),0,False)
        paint(ell(ex-.045,ey-.055,.034,.030,.13),
              np.array([.87,.90,.91]),0,False)
        paint(ell(ex+.035,ey+.045,.012,.011,.10),
              np.array([.44,.47,.49]),0,False)

    # Nose, philtrum, mouth, and occasional visible tongue.
    ny=.37 if j!=2 else .22
    if cat:
        nose=triangle([(-.13,ny-.055),(.13,ny-.055),(0,ny+.10)],.025)
        nosecol=np.array([.27,.16,.15]) if j==3 else dark*.55
    else:
        nose=ell(0,ny,.19 if j!=4 else .14,.12,.05)
        nosecol=np.array([.035,.029,.027])
    paint(nose,nosecol,.007,False)
    if not cat:
        paint(ell(-.045,ny-.045,.065,.026,.08),np.array([.15,.14,.13]),0,False)
    # Distance to short curved line segments is used only for drawing.
    def line(points,width,color,opacity=1):
        ds=np.full((n,n),1e6)
        for a,b in zip(points[:-1],points[1:]):
            a=np.array(a); b=np.array(b); d=b-a
            tt=np.clip(((X-a[0])*d[0]+(Y-a[1])*d[1])/(d@d+1e-9),0,1)
            ds=np.minimum(ds,np.sqrt((X-a[0]-tt*d[0])**2+(Y-a[1]-tt*d[1])**2))
        paint(np.clip((width-ds)/.012+.5,0,1)*opacity,color,0,False)
    line([(0,ny+.07),(0,ny+.23)],.012,black,.75)
    for s in [-1,1]:
        line([(0,ny+.23),(s*.13,ny+.26),(s*.25,ny+.20)],.012,black,.65)
    if not cat and t%5==2:
        paint(ell(0,ny+.35,.17,.14,.06),black,0,False)
        paint(ell(0,ny+.40,.10,.13,.07),np.array([.63,.32,.34]),.005,False)
    if cat:
        for s in [-1,1]:
            for k in range(3):
                y0=.43+k*.075
                line([(s*.28,y0),(s*.72,y0+(k-1)*.09),
                      (s*1.15,y0+(k-1)*.17)],.005,white,.40)
    # Image formation: fixed stochastic illumination, mild blur, and sensor noise.
    image=np.clip(image,0,1)
    image=image**rng.uniform(.90,1.12)
    image*=rng.uniform(.85,1.10)*np.array([1+rng.uniform(-.035,.035),1,1+rng.uniform(-.04,.04)])
    image=gaussian_filter(image,(rng.uniform(.15,.6),rng.uniform(.15,.6),0))
    image=image.reshape(64,2,64,2,3).mean(axis=(1,3))
    image+=rng.normal(0,.006,image.shape)
    image=np.clip(image,0,1)
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)

if __name__=="__main__":
    labels=[]
    for batch in range(48):
        arr=[]
        for t in [batch*2,batch*2+1]:
            for j in range(8):
                arr.append(render(j,t)); labels.append(j)
        np.save(f"/work/probes_{batch:02d}.npy",np.stack(arr).reshape(16,-1))
    palette=np.array([[.9,.86,.77],[.72,.62,.44],[.46,.30,.18],[.18,.12,.09],
                      [.77,.48,.19],[.13,.13,.14],[.58,.58,.57],[.95,.95,.94],
                      [.40,.48,.31],[.48,.55,.65],[.60,.47,.40],[.32,.27,.22],
                      [.83,.72,.58],[.27,.25,.23],[.50,.36,.22],[.68,.62,.54]])
    rng=np.random.default_rng(16004000)
    controls=[]
    for textured in [False,True]:
        for color in palette:
            z=np.broadcast_to(color,(64,64,3)).copy()
            if textured:
                noise=gaussian_filter(rng.normal(size=(64,64)),(.7,2.0))
                z+=.11*(noise/noise.std())[...,None]
            controls.append(((np.clip(z,0,1).transpose(2,0,1)-.5)/.25).astype(np.float32))
    for batch in [48,49]:
        np.save(f"/work/probes_{batch:02d}.npy",
                np.stack(controls[(batch-48)*16:(batch-47)*16]).reshape(16,-1))
    np.save("/work/probe_labels.npy",np.array(labels))
'''
Path("/work/render_probes.py").write_text(script)
exec(compile(script,"/work/render_probes.py","exec"),{"__name__":"__main__"})
print("Created 48 portrait batches and 2 color-control batches, each with 16 fixed inputs.")
a=np.load("/work/probes_00.npy").reshape(16,3,64,64)
chars=np.array(list(" .:-=+*#%@"))
for j in [0,1,2,3,4,5,6,7]:
    lum=(a[j]*.25+.5).mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
    print("Breed",j)
    print("\n".join("".join(chars[np.clip((r*9).astype(int),0,9)]) for r in lum))
