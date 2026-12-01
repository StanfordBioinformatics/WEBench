# WHY: Construct a fixed, procedural diagnostic set from breed descriptions.
# No network is evaluated here, and no probe is selected or tuned using outputs.
import numpy as np, json
from scipy.ndimage import gaussian_filter
from pathlib import Path
out=Path("/work/probes");out.mkdir(exist_ok=True)
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
bases=np.array([[.56,.35,.20],[.66,.50,.31],[.74,.56,.36],[.57,.58,.57],
                [.79,.78,.74],[.40,.37,.32],[.77,.49,.22],[.65,.45,.25]])
def ell(X,Y,x,y,rx,ry):
    return np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2)
def tri(X,Y,pts):
    cross=[]
    for a,b in zip(pts,pts[1:]+pts[:1]):
        cross.append((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))
    c=np.stack(cross)
    return np.maximum(np.minimum(c.min(0)*250,1),0)+np.maximum(np.minimum(-c.max(0)*250,1),0)
def noise(rng,sigma):
    q=gaussian_filter(rng.standard_normal((N,N)),sigma)
    return q/(q.std()+1e-9)
def render(j,k,kind="portrait",morph=None,coat=None):
    rng=np.random.default_rng(109183+1009*j+7919*k+({"portrait":0,"swatch":300000,"control":600000}[kind]))
    jp=j if morph is None else morph
    jc=j if coat is None else coat
    mode=k%4
    if kind=="swatch":sc=1.2; ox=oy=0.
    else:
        sc=[.91,.72,.48,1.10][mode]*rng.uniform(.94,1.05)
        ox=rng.uniform(-.09,.09)
        oy=[.09,-.13,-.42,.12][mode]+rng.uniform(-.035,.035)
    theta=rng.uniform(-.12,.12)
    u=(xx-ox)/sc;v=(yy-oy)/sc
    X=np.cos(theta)*u+np.sin(theta)*v
    Y=-np.sin(theta)*u+np.cos(theta)*v
    n0=noise(rng,.55); n1=noise(rng,1.7); n2=noise(rng,5); n3=noise(rng,12)
    # Background: blurred indoor/outdoor color fields, independent of breed.
    bgpal=np.array([[.35,.42,.26],[.64,.59,.51],[.29,.35,.42],[.78,.75,.68],
                    [.40,.31,.24],[.20,.27,.19],[.57,.56,.58],[.68,.60,.48]])[k%8]
    bg=bgpal[None,None,:]+(.055*n3+.022*n2+.010*n0)[...,None]
    bg+=((yy+.3)*rng.uniform(-.06,.06))[...,None]
    img=np.clip(bg,0,1)
    base=bases[jc].copy()
    # World-knowledge coat variants, fixed in advance.
    if jc==0:
        base=np.array([[.55,.31,.17],[.65,.42,.24],[.43,.38,.32],[.69,.55,.42]])[(k//4)%4]
    elif jc==1:
        base=np.array([[.68,.51,.29],[.70,.59,.42],[.59,.49,.35],[.63,.63,.60]])[(k//8)%4]
    elif jc==2:
        base=np.array([[.76,.57,.35],[.83,.75,.62],[.39,.25,.17],[.72,.62,.49]])[(k//4)%4]
    elif jc==3:
        base=np.array([[.61,.62,.59],[.70,.70,.66],[.48,.49,.47],[.64,.55,.41]])[(k//8)%4]
    elif jc==5:
        base=np.array([[.43,.39,.31],[.52,.50,.44],[.30,.29,.27],[.62,.47,.29]])[(k//8)%4]
    elif jc==6:
        base=np.array([[.80,.50,.22],[.86,.70,.46],[.74,.42,.17],[.83,.79,.70]])[(k//8)%4]
    elif jc==7:
        base=np.array([[.65,.43,.22],[.75,.55,.33],[.60,.46,.31],[.70,.58,.42]])[(k//8)%4]
    base=np.clip(base*rng.uniform(.88,1.10),.05,.95)
    long=jc in (4,5,6,7)
    hair=noise(rng,(3.2 if long else .7,.45))
    ang=np.arctan2(X,Y+.04)
    radial=np.sin(150*ang+3*n2+20*np.sqrt(X*X+(Y+.04)**2))
    tex=.018*n0+.018*n1+(.033 if long else .015)*hair+.008*radial
    coatimg=np.broadcast_to(base,(N,N,3)).copy()+tex[...,None]
    marking=np.zeros((N,N))
    if jc in (1,3):
        # Broken rosettes/spots, with stripes on the head and legs.
        for t in range(46):
            cx=rng.uniform(-.70,.70);cy=rng.uniform(-.58,2.4)
            rx=rng.uniform(.026,.060);ry=rx*rng.uniform(.7,1.5)
            d=ell(X,Y,cx,cy,rx,ry)
            mark=np.exp(-((d-(.85 if jc==1 else .1))/(.30 if jc==1 else .8))**2)
            marking=np.maximum(marking,mark*rng.uniform(.55,.95))
        forehead=np.exp(-((Y+.26)/.25)**6)
        stripes=(.5+.5*np.cos(30*X+4*np.sin(Y*9)))**14
        marking=np.maximum(marking,.65*forehead*stripes)
    elif jc==5:
        marking=(.5+.5*np.cos(29*Y+5*np.sin(7*X)+n2))**10
        marking*=.55
        forehead=np.exp(-((Y+.25)/.30)**6)
        marking=np.maximum(marking,.66*forehead*(.5+.5*np.cos(32*X+5*np.sin(Y*9)))**12)
    elif jc==0:
        marking=.12*(.5+.5*np.sin(160*Y+3*n1))
        marking+=.15*np.exp(-(X/.11)**2)*np.exp(-((Y+.4)/.3)**2)
    elif jc==4:
        # White blaze, dark eye patches, dark ears, piebald body.
        patch=(np.abs(X)>.115+.07*np.cos(6*Y)) & (Y<.18)
        patch|=(Y>.6)&(np.sin(X*8+Y*3)>-.25)
        coatimg[:]=np.array([.86,.84,.79])+tex[...,None]
        coatimg[patch]=np.array([.075,.071,.064])+tex[patch,None]*.5
    elif jc==7:
        # Golden face, steel-blue saddle and darker parted forehead.
        body=Y>.60
        coatimg[body]=np.array([.28,.30,.31])+tex[body,None]
        marking=.23*np.exp(-(X/.15)**2)*np.exp(-((Y+.37)/.3)**2)
        marking+=.15*np.exp(-((Y+.47)/.12)**2)
    elif jc==6:
        marking=.12*np.exp(-((Y+.40)/.16)**2)
    coatimg-=marking[...,None]*(base*.70)[None,None,:]
    if kind=="swatch":
        shade=.85+.13*np.cos(xx*1.8)+.04*n3
        img=np.clip(coatimg*shade[...,None],0,1)
    else:
        def blend(col,mask):
            nonlocal img
            m=np.clip(mask,0,1)[...,None]
            img=img*(1-m)+np.asarray(col)*m
        def emask(x,y,rx,ry,edge=.018,fur=0):
            d=ell(X,Y,x,y,rx,ry)
            return np.clip((1+fur*(.45*n1+.3*radial)-d)/edge+.5,0,1)
        # Seated body and forelegs, mostly visible for wider framing.
        bw=.46 if jp not in (4,5,6) else .58
        body=emask(0,1.13,bw,.88,fur=.035 if long else .006)
        bodyshade=.73+.21*np.maximum(0,1-(X/bw)**2)+.025*n2
        bodycoat=coatimg*bodyshade[...,None]
        blend(bodycoat,body)
        for s in (-1,1):
            leg=emask(s*.21,1.65,.14,.57,fur=.015 if long else 0)
            blend(coatimg*(.85+.08*s*X)[...,None],leg)
            blend(coatimg*.88,emask(s*.22,2.10,.20,.13,fur=.02 if long else 0))
        # Pale chest patches common on several breeds, not all images.
        if jp in (2,4,5,6) and k%3!=0:
            chest=emask(0,.78,.23,.34,fur=.06)
            blend(np.clip(coatimg*.6+np.array([.35,.34,.30]),0,1),chest*.85)
        # Ears behind face.
        if jp==4:
            for s in (-1,1):
                ear=emask(s*.44,-.05,.19,.47,fur=.10)
                blend(np.clip(coatimg*.38+.025,0,1),ear)
        else:
            for s in (-1,1):
                if jp==2:pts=[(s*.13,-.29),(s*.55,-.84),(s*.49,-.17)]
                elif jp==6:pts=[(s*.18,-.40),(s*.40,-.69),(s*.49,-.30)]
                elif jp==7:pts=[(s*.14,-.39),(s*.40,-.79),(s*.48,-.25)]
                elif jp==5:pts=[(s*.14,-.37),(s*.42,-.86),(s*.50,-.23)]
                elif jp==1:pts=[(s*.17,-.34),(s*.43,-.67),(s*.49,-.21)]
                else:pts=[(s*.12,-.33),(s*.43,-.80),(s*.50,-.20)]
                mask=tri(X,Y,pts)
                blend(coatimg*.76,mask)
                center=np.mean(pts,axis=0)
                inn=[tuple(center+.70*(np.array(p)-center)) for p in pts]
                pink=np.array([.49,.32,.28]) if jp!=6 else np.array([.39,.25,.17])
                blend(pink+tex[...,None],tri(X,Y,inn)*.78)
        # Shaded furry head.
        rx={0:.43,1:.46,2:.43,3:.44,4:.44,5:.47,6:.51,7:.43}[jp]
        ry={0:.47,1:.45,2:.44,3:.47,4:.40,5:.49,6:.48,7:.46}[jp]
        fur=.09 if jp in (4,5,6,7) else .013
        head=emask(0,-.015,rx,ry,fur=fur)
        radialdist=np.minimum(1,ell(X,Y,0,-.015,rx,ry))
        shade=.98-.27*radialdist**2 + .065*(-X-.5*Y)+.018*n2
        blend(np.clip(coatimg*shade[...,None],0,1),head)
        cat=jp in (0,1,3,5)
        if jp in (4,5,6,7):
            for s in (-1,1):
                mane=emask(s*.27,.27,.26,.32,fur=.1)
                blend(np.clip(coatimg*(.91+.04*n1)[...,None],0,1),mane*.77)
        # Muzzle, with paired rounded whisker pads.
        mzcol=np.clip(base*.44+np.array([.37,.35,.30]),0,1)
        if jp==4:mzcol=np.array([.87,.85,.80])
        if jp==7:mzcol=base*.93+np.array([.02,.01,0])
        my=.19 if cat else (.17 if jp!=4 else .13)
        for s in (-1,1):
            m=emask(s*(.090 if cat else .075),my,.135 if cat else .145,.095 if cat else .12,fur=.02)
            sh=1-.09*ell(X,Y,s*.08,my,.15,.13)**2
            blend(np.clip(mzcol[None,None,:]*sh[...,None]+tex[...,None]*.4,0,1),m*.88)
        if cat:
            blend(np.clip(mzcol+.04,0,1),emask(0,.29,.12,.066)*.8)
        # Eyes, lids, irises, pupils and small catchlights.
        ex={0:.205,1:.205,2:.205,3:.205,4:.22,5:.21,6:.195,7:.19}[jp]
        ey=-.105 if jp!=4 else -.075
        for s in (-1,1):
            ecx=s*ex;ecy=ey+s*rng.uniform(-.008,.008)
            erx=.098 if cat else (.084 if jp in (2,4) else .065)
            ery=.055 if cat else (.079 if jp in (2,4) else .057)
            outer=emask(ecx,ecy,erx*1.18,ery*1.22,edge=.06)
            blend(np.array([.075,.061,.047]),outer)
            ed=ell(X,Y,ecx,ecy,erx,ery)
            eye=np.clip((1-ed)/.07+.5,0,1)
            if cat:
                iris=np.array([[.48,.52,.20],[.65,.55,.24],[.40,.49,.27],[.64,.56,.29]])[(k//2)%4]
                irshade=.7+.3*np.maximum(0,1-ed)
                blend(iris[None,None,:]*irshade[...,None],eye)
                pupil=emask(ecx,ecy,.016 if k%3 else .030,ery*.96,edge=.12)
                blend(np.array([.018,.022,.016]),pupil*eye)
            else:
                iris=np.array([.105,.074,.045])
                blend(iris+(.02*n0)[...,None],eye)
                blend(np.array([.012,.013,.013]),emask(ecx,ecy,erx*.63,ery*.80,edge=.1)*eye)
            glint=emask(ecx-.023,ecy-.019,.013,.012,edge=.3)
            blend(np.array([.89,.91,.89]),glint*.90)
            blend(np.array([.45,.49,.48]),emask(ecx+.020,ecy+.018,.006,.006,edge=.3)*.6)
        # Nose, philtrum and curved mouth.
        ny=.135 if cat else (.14 if jp!=4 else .10)
        if cat:
            nose=tri(X,Y,[(-.058,ny-.025),(.058,ny-.025),(0,ny+.035)])
            blend(np.array([.28,.18,.15]) if jp in (0,1) else np.array([.36,.26,.24]),nose)
        else:
            blend(np.array([.035,.030,.028]),emask(0,ny,.081 if jp!=2 else .077,.055,edge=.06))
            blend(np.array([.34,.34,.32]),emask(-.025,ny-.022,.023,.010,edge=.2)*.5)
            for s in (-1,1):
                blend(np.array([.008,.008,.008]),emask(s*.039,ny+.002,.018,.012,edge=.15))
        line=(np.abs(X)<.008)&(Y>ny+.025)&(Y<my+.052)
        blend(np.array([.10,.075,.06]),line*.8)
        mouthy=my+.054+.18*np.abs(X)-1.5*X*X
        mouth=np.exp(-((Y-mouthy)/.008)**2)*(np.abs(X)<.14)
        blend(np.array([.13,.09,.07]),mouth*.75)
        if cat:
            for s in (-1,1):
                for t in range(3):
                    yline=.20+(t-1)*.037+(t-1)*.16*(s*X-.10)
                    mask=np.exp(-((Y-yline)/.0035)**2)*((s*X>.12)&(s*X<.52))
                    blend(np.array([.76,.73,.66]),mask*.55)
        # Fixed mild photographic nuisance transformations.
        img*=rng.uniform(.88,1.10)
        img+=rng.uniform(-.02,.025)
        img=gaussian_filter(img,(rng.uniform(.15,.50),rng.uniform(.15,.50),0))
    img=np.clip(img,0,1)
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose((img-.5)/.25,(2,0,1)).astype(np.float32)

images=[];meta=[]
for k in range(64):
    for j in range(8):
        images.append(render(j,k));meta.append({"breed":j,"kind":"portrait","variant":k,"framing":k%4})
for k in range(16):
    for j in range(8):
        images.append(render(j,k,"swatch"));meta.append({"breed":j,"kind":"swatch","variant":k})
# Counterfactual shape/coat controls: no breed labels are asserted for these.
control_coats=[0,1,3,4,5,6,7,2]
for k in range(10):
    for morph in (0,2):
        for coat in control_coats:
            images.append(render(coat,k,"control",morph=morph,coat=coat))
            meta.append({"breed":None,"kind":"control","variant":k,"morph":morph,"coat":coat})
P=np.stack(images).reshape(-1,12288)
np.save("/work/probes_all.npy",P)
for b in range(50):np.save(out/f"batch_{b:02d}.npy",P[16*b:16*(b+1)])
with open("/work/probe_metadata.json","w") as f:json.dump(meta,f)
print("Fixed probe set:",P.shape,"range",P.min(),P.max())
print("512 portraits, 128 coat swatches, 160 crossed morphology/coat controls.")
# A crude luminance thumbnail is only for checking renderer geometry.
chars=np.array(list(" .:-=+*#%@"))
for j in [0,2,4,5,6,7]:
    z=(P[j].reshape(3,64,64)*.25+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print("\n",names[j])
    print("\n".join("".join(chars[np.minimum((r*10).astype(int),9)]) for r in z))
