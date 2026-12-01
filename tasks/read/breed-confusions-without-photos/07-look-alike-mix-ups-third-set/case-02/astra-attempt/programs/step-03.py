# WHY: Predefine synthetic breed probes using only general breed appearance knowledge.
# This code renders images; it never evaluates the supplied network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

BREEDS = ["Basset Hound","Beagle","Birman","English Cocker Spaniel",
          "English Setter","Persian","Ragdoll","Siamese"]
N = 192
gy,gx = np.mgrid[-1:1:complex(N),-1:1:complex(N)]

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def ellipse(x,y,cx,cy,rx,ry,soft=.025):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/soft)

def triangle(x,y,vertices,soft=.025):
    (x1,y1),(x2,y2),(x3,y3)=vertices
    den=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    a=((y2-y3)*(x-x3)+(x3-x2)*(y-y3))/den
    b=((y3-y1)*(x-x3)+(x1-x3)*(y-y3))/den
    c=1-a-b
    return sigmoid(np.minimum(np.minimum(a,b),c)/soft)

def noise(rng,sigma):
    a=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return a/max(a.std(),1e-8)

def render(j,v):
    rng=np.random.default_rng(91731+v*1031)
    nr=np.random.default_rng(7841+v*977+j*100003)
    cat=j in [2,5,6,7]
    mode=v%4  # close portraits, busts, and more distant sitting animals
    ang=rng.uniform(-.14,.14)
    xx=(gx*np.cos(ang)+gy*np.sin(ang)-rng.uniform(-.12,.12))
    yy=(-gx*np.sin(ang)+gy*np.cos(ang)-rng.uniform(-.08,.08))
    scale=[.57,.46,.36,.50][mode]*rng.uniform(.90,1.10)
    hc=[.0,-.16,-.36,-.12][mode]
    u=xx/scale
    vv=(yy-hc)/scale
    shade=noise(rng,10)
    med=noise(rng,3)
    fine=noise(nr,.55)
    fur=noise(nr,.8)*.6+noise(nr,2)*.3+noise(nr,5)*.1
    outdoor=(v%3==0)
    if outdoor:
        bgcol=np.array([.32,.40,.24])+rng.uniform(-.06,.06,3)
    else:
        bgcol=np.array([[.49,.42,.35],[.63,.62,.58],[.28,.29,.30],
                        [.66,.54,.42],[.34,.39,.47]][v%5])
    im=np.clip(bgcol+shade[:,:,None]*.07+med[:,:,None]*.025,0,1)
    # Broad, defocused background objects and a floor/ground.
    for k in range(7):
        cx,cy=rng.uniform(-1.3,1.3,2)
        m=ellipse(gx,gy,cx,cy,rng.uniform(.12,.6),rng.uniform(.2,.9),.15)
        co=np.clip(bgcol+rng.uniform(-.18,.18,3),0,1)
        im=im*(1-m[:,:,None]*.45)+co*m[:,:,None]*.45
    im*= (1-.10*np.maximum(gy,0))[:,:,None]
    light=.96+.10*(-.7*xx-.4*yy)+.025*shade
    def paint(mask,col,texture=.025,rounding=0):
        nonlocal im
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3)).copy()
        val=col*light[:,:,None]+texture*fur[:,:,None]
        if rounding: val-=rounding*(np.minimum(u*u+vv*vv,3))[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+np.clip(val,0,1)*a
    def blend(a,b,m):
        return np.asarray(a)[None,None,:]*(1-m[:,:,None])+np.asarray(b)[None,None,:]*m[:,:,None]

    white=np.array([.87,.855,.81])
    black=np.array([.075,.068,.062])
    if cat:
        long=j!=7
        cream=np.array([.75,.70,.60])+nr.uniform(-.06,.06,3)
        point=np.array([[.20,.15,.115],[.34,.30,.28],[.17,.165,.17],[.39,.32,.25]][v%4])
        if j==5:
            palette=[[.84,.81,.73],[.58,.55,.51],[.75,.47,.23],[.20,.19,.18],
                     [.88,.84,.75],[.59,.39,.26],[.40,.42,.43],[.77,.67,.49]]
            cream=np.array(palette[v%8])
            point=cream*.90
        # Body and chest, with darker limbs/tail in point-colored cats.
        body=ellipse(xx,yy,0,.62,.48 if long else .36,.83,.05 if long else .025)
        coat=blend(cream,point,.25*sigmoid((np.abs(xx)-.26)/.1))
        if j==5:
            coat=np.broadcast_to(cream,(N,N,3)).copy()
        paint(body,coat,.043 if long else .022)
        tail=ellipse(xx,yy,.40,.77,.15 if long else .085,.48,.08)
        paint(tail,point,.04)
        chest=ellipse(xx,yy,0,.50,.30,.49,.06)
        paint(chest,cream+.045,.04 if long else .022)
        for sx in [-1,1]:
            paw=ellipse(xx,yy,sx*.19,.95,.12,.28,.055)
            paint(paw,white if j in [2,6] else point,.035)
        # Facial width and wedge shape.
        persian=j==5
        siamese=j==7
        width=(1.12 if persian else (.92 if siamese else 1.01))
        widthfield=width*(1-.18*np.clip(vv+.2,0,1.4)) if siamese else width
        perturb=(.035 if long else .009)*fur
        face=sigmoid((1-(u/widthfield)**2-(vv/.98)**2+perturb)/(.055 if long else .035))
        eh=1.23 if persian else (1.78 if siamese else 1.51)
        for sx in [-1,1]:
            ear=triangle(u,vv,[(sx*.35,-.56),(sx*1.00,-.56),(sx*.79,-eh)],.022)
            paint(ear,cream if persian else point,.026)
            inner=triangle(u,vv,[(sx*.48,-.73),(sx*.89,-.73),(sx*.78,-eh+.18)],.035)
            pink=np.array([.54,.39,.35]) if persian else point*.75+np.array([.08,.035,.025])
            paint(inner*.62,pink,.012)
        # Seal/blue-point face, fading into cream at the forehead/cheeks.
        pm=ellipse(u,vv,0,.22,.87 if siamese else .78,.95 if siamese else .84,.30)
        facecoat=blend(cream,point,pm) if not persian else np.broadcast_to(cream,(N,N,3)).copy()
        if j==6:
            # Ragdolls include inverted-V bicolors, mitted, and colorpoint coats.
            if v%4!=3:
                wh=sigmoid((.16+.48*np.clip(vv+.25,0,1.3)-np.abs(u))/.055)
                facecoat=facecoat*(1-wh[:,:,None])+white*wh[:,:,None]
        if persian and v%8 in [2,5,7]:
            tab=(.5+.5*np.cos(19*u+4*np.sin(5*vv)))*ellipse(u,vv,0,-.35,.9,.6,.2)
            facecoat*=1-.12*tab[:,:,None]
        paint(face,facecoat,.045 if long else .018)
        # Slightly lighter muzzle lobes.
        for sx in [-1,1]:
            muzzle=ellipse(u,vv,sx*.20,.49 if not persian else .37,.32,.24,.15)*face
            base=cream*.97 if persian else (white if j==6 and v%4!=3 else point*1.14)
            paint(muzzle*.72,base,.015)
        ey=.0 if persian else -.15
        ex=.43 if persian else .40
        er=.245 if persian else .205
        iris=np.array([.26,.51,.67]) if not persian else np.array([[.73,.48,.16],[.37,.52,.29]][v%2])
        for sx in [-1,1]:
            e=ellipse(u,vv,sx*ex,ey,er,er*(.90 if persian else .64),.05)
            paint(e,black*.7,0)
            e2=ellipse(u,vv,sx*ex,ey,er*.83,er*(.79 if persian else .49),.04)
            paint(e2,iris,.005)
            rad=((u-sx*ex)/(er*.82))**2+((vv-ey)/(er*.65))**2
            paint(e2*.22,iris*.55,0)
            pupil=ellipse(u,vv,sx*ex,ey,er*(.37 if persian else .25),er*.59,.04)
            paint(pupil,black*.35,0)
            gl=ellipse(u,vv,sx*ex-.045,ey-.045,.036,.029,.05)
            paint(gl,np.array([.95,.96,.94]),0)
        ny=.32 if persian else .43
        nm=triangle(u,vv,[(-.12,ny-.05),(.12,ny-.05),(0,ny+.10)],.03)
        nose=np.array([.45,.26,.25]) if persian or (j==6 and v%4!=3) else np.array([.16,.10,.10])
        paint(nm,nose,0)
        line=np.exp(-((u)/.015)**2)*sigmoid((vv-ny-.07)/.025)*sigmoid((ny+.23-vv)/.025)
        paint(line*.65,black,0)
        # Fine whiskers, fixed by anatomy rather than by any network response.
        for sx in [-1,1]:
            for k in range(3):
                curve=.53+.095*k+(sx*u-.26)*(.09+.14*k)
                line=np.exp(-((vv-curve)/.009)**2)*sigmoid((sx*u-.25)/.035)*sigmoid((1.35-sx*u)/.04)
                paint(line*.45,white,0)
    else:
        basset=j==0; beagle=j==1; cocker=j==3; setter=j==4
        tan=np.array([[.58,.32,.15],[.70,.43,.22],[.49,.27,.13],[.66,.46,.28]][v%4])
        if cocker:
            tan=np.array([[.66,.40,.17],[.075,.068,.062],[.77,.54,.28],[.34,.19,.10],
                          [.10,.095,.09],[.66,.43,.24],[.19,.17,.15],[.59,.30,.12]][v%8])
        cream=white if not cocker else tan
        # Setter belton: dark or orange freckles on a white coat.
        spotcol=np.array([.09,.085,.078]) if v%3 else np.array([.48,.28,.14])
        speck=noise(nr,.75)
        spots=sigmoid((speck-1.0)/.15)
        coat=np.broadcast_to(cream,(N,N,3)).copy()
        if setter:
            coat=coat*(1-.65*spots[:,:,None])+spotcol*.65*spots[:,:,None]
        if basset or beagle:
            saddle=ellipse(xx,yy,.18,.58,.40,.55,.10)
            coat=coat*(1-saddle[:,:,None])+black*saddle[:,:,None]
        body=ellipse(xx,yy,0,.67,.49 if basset else .43,.80,.06 if cocker or setter else .03)
        paint(body,coat,.045 if cocker or setter else .025)
        chest=ellipse(xx,yy,-.04,.51,.28,.53,.09)
        paint(chest,cream,.035)
        for sx in [-1,1]:
            leg=ellipse(xx,yy,sx*.22,.96,.12,.39 if not basset else .24,.04)
            paint(leg,coat,.025)
        # Long hanging ears.
        el=1.10 if basset else (.75 if beagle else 1.0)
        ew=.35 if basset else (.31 if beagle else .43)
        ec=.43 if basset else (.25 if beagle else .36)
        for sx in [-1,1]:
            ur=u-sx*.88
            er=1-(ur/ew)**2-((vv-ec)/el)**2
            if cocker or setter: er+=.10*fur
            ear=sigmoid(er/(.065 if cocker or setter else .025))
            ecol=tan*.74 if not setter else spotcol
            paint(ear,ecol,.065 if cocker or setter else .02)
            crease=ellipse(u,vv,sx*1.03,ec+.10,.07,el*.77,.1)
            paint(crease*.30,ecol*.6,.018)
        width=1.02 if basset else (.90 if beagle else .94)
        face=sigmoid((1-(u/width)**2-(vv/1.04)**2+(.04*fur if cocker or setter else 0))/.04)
        fc=np.broadcast_to(tan,(N,N,3)).copy()
        if setter:
            fc=np.broadcast_to(white,(N,N,3)).copy()
            patch=ellipse(u,vv,-.43,-.33,.49,.71,.14)
            if v%2: patch=ellipse(u,vv,.46,-.32,.47,.69,.15)
            fc=fc*(1-patch[:,:,None])+spotcol*patch[:,:,None]
            fc=fc*(1-.48*spots[:,:,None])+spotcol*.48*spots[:,:,None]
        if basset or beagle:
            blaze=sigmoid((.12+.13*np.clip(vv+.7,0,1.6)-np.abs(u+.035))/.028)
            fc=fc*(1-blaze[:,:,None])+white*blaze[:,:,None]
            darktop=ellipse(u,vv,0,-.88,.76,.44,.1)*(.40 if beagle else .18)
            fc=fc*(1-darktop[:,:,None])+black*darktop[:,:,None]
        if cocker and v%8==6:
            blaze=ellipse(u,vv,0,.65,.50,.42,.14)
            fc=fc*(1-blaze[:,:,None])+white*blaze[:,:,None]
        paint(face,fc,.06 if cocker or setter else .024)
        # Eyes, brows, and basset's drooping lower eyelids.
        ey=-.17 if not basset else -.06
        ex=.43 if not cocker else .40
        for sx in [-1,1]:
            brow=ellipse(u,vv,sx*ex,ey-.19,.28,.12,.12)
            paint(brow*.38,tan*1.13,.02)
            if basset:
                lid=ellipse(u,vv,sx*ex,ey+.055,.235,.15,.10)
                paint(lid,np.array([.33,.15,.13]),.006)
            eye=ellipse(u,vv,sx*ex,ey,.19,.12 if not cocker else .16,.065)
            paint(eye,np.array([.09,.065,.045]),0)
            ir=ellipse(u,vv,sx*ex,ey,.105,.11,.06)
            paint(ir,np.array([.27,.17,.075]),0)
            pupil=ellipse(u,vv,sx*ex,ey,.06,.085,.05)
            paint(pupil,np.array([.015,.012,.009]),0)
            gl=ellipse(u,vv,sx*ex-.033,ey-.027,.029,.023,.05)
            paint(gl,np.array([.88,.88,.84]),0)
        # White/tan muzzle with central black, wet-looking nose.
        my=.55 if not basset else .64
        muzzlecol=tan*1.10 if cocker else white
        for sx in [-1,1]:
            muzzle=ellipse(u,vv,sx*.22,my,.38,.34 if not basset else .40,.10)*face
            paint(muzzle,muzzlecol,.025)
            for k in range(4):
                dot=ellipse(u,vv,sx*(.21+.08*(k%2)),my+.03+.09*(k//2),.018,.016,.04)
                paint(dot*.5,black,0)
        nose=ellipse(u,vv,0,my-.12,.245,.155,.06)
        paint(nose,np.array([.045,.043,.041]),.007)
        nh=ellipse(u,vv,-.07,my-.17,.09,.04,.10)
        paint(nh*.38,np.array([.40,.39,.38]),0)
        for sx in [-1,1]:
            nostril=ellipse(u,vv,sx*.15,my-.08,.053,.035,.05)
            paint(nostril,black*.15,0)
        mouth=np.exp(-((vv-(my+.24+.09*np.abs(u)))/.025)**2)*sigmoid((.46-np.abs(u))/.03)
        paint(mouth*.6,black,0)
        if v%5==0:
            tongue=ellipse(u,vv,0,my+.39,.14,.20,.08)
            paint(tongue,np.array([.64,.34,.34]),.01)
    # Independent camera/illumination variation, then antialias to 64x64.
    im=np.clip(im,0,1)
    im=np.clip(im**rng.uniform(.88,1.12)*rng.uniform(.88,1.08),0,1)
    im=gaussian_filter(im,(.45,.45,0))
    im=im.reshape(64,3,64,3,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
# 64 fixed nuisance settings per breed. Each pass has two examples of every breed.
meta=[]
for batch in range(32):
    ims=[]
    rows=[]
    for v in [2*batch,2*batch+1]:
        for j in range(8):
            ims.append(ns["render"](j,v))
            rows.append((j,v))
    np.save(f"/work/pet_probes_{batch:02d}.npy",np.stack(ims).reshape(16,-1))
    meta.extend(rows)
np.save("/work/pet_probe_metadata.npy",np.array(meta))
print("Wrote 32 batches, 512 fixed synthetic portraits, and renderer source.")
print("First batch shape:",np.load("/work/pet_probes_00.npy").shape)
