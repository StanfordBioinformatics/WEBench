# WHY: Construct a fixed, world-knowledge-based probe ensemble, without evaluating
# any network or selecting inputs using network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

N=128
YY,XX=np.mgrid[0:N,0:N].astype(float)
XX=(XX+.5)/N; YY=(YY+.5)/N
def smooth(x,w=.012):
    return np.clip(.5+x/w,0,1)
def ellipse(x,y,cx,cy,rx,ry,w=.018):
    return smooth(1-((x-cx)/rx)**2-((y-cy)/ry)**2,w)
def triangle(x,y,pts,w=.012):
    p=np.asarray(pts,float)
    area=np.cross(p[1]-p[0],p[2]-p[0])
    ds=[]
    for i in range(3):
        a,b=p[i],p[(i+1)%3]
        ds.append(np.sign(area)*((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/np.linalg.norm(b-a))
    return smooth(np.minimum.reduce(ds),w)
def render(j,seed,family):
    rng=np.random.default_rng(91837+seed*103+family*100003)
    x,y=XX.copy(),YY.copy()
    # Background has no breed-dependent choice.
    bg=np.array([[.32,.38,.23],[.60,.53,.42],[.69,.69,.64],
                 [.28,.30,.31],[.45,.41,.37],[.28,.43,.27]])[seed%6]
    noise=gaussian_filter(rng.normal(size=(N,N)),3)
    broad=gaussian_filter(rng.normal(size=(N,N)),12)
    broad=broad/(broad.std()+1e-9)
    im=np.clip(bg[None,None,:]*(.93+.12*y[...,None])+
               .09*broad[...,None]+.07*noise[...,None],0,1)
    # Mild background structure, blurred to emulate depth of field.
    bands=.035*np.sin(x*(10+seed%8)+y*3)
    im=np.clip(im+bands[...,None],0,1)
    # Shared framing/pose perturbations.
    scale=(.85+.22*rng.random()) if family==0 else (.57+.20*rng.random())
    if family==2: scale=1.
    tx=rng.uniform(-.07,.07); ty=rng.uniform(-.04,.06)
    angle=rng.uniform(-.14,.14)
    u=(x-.5-tx)/scale; v=(y-.51-ty)/scale
    x=.5+np.cos(angle)*u+np.sin(angle)*v
    y=.51-np.sin(angle)*u+np.cos(angle)*v
    fine=rng.normal(size=(N,N))
    tex=.55*gaussian_filter(fine,.55)+.30*gaussian_filter(fine,1.7)+.15*gaussian_filter(fine,4)
    tex=tex/(tex.std()+1e-9)
    cat=j in [2,4,5,6]
    longfur=j in [2,4,5]
    if longfur:
        strands=gaussian_filter(rng.normal(size=(N,N)),(.4,2.4))
    else:
        strands=gaussian_filter(rng.normal(size=(N,N)),(.5,1.0))
    strands=strands/(strands.std()+1e-9)
    light=1+.17*(.5-x)-.10*(y-.5)
    white=np.array([.88,.85,.78])
    cream=np.array([.77,.68,.53])
    seal=np.array([.20,.15,.12])
    blue=np.array([.36,.39,.41])
    brown=np.array([.53,.32,.17])
    black=np.array([.12,.12,.12])
    # Coat variation specified from common breed appearances.
    if j==0: base=white; point=[brown,black][seed%2]
    elif j==1: base=[brown,blue,black,np.array([.71,.59,.43])][seed%4]; point=base*.60
    elif j==2: base=white*.95; point=[seal,blue*.68][seed%2]
    elif j==3: base=[brown,np.array([.64,.40,.22]),np.array([.33,.24,.17])][seed%3]; point=black
    elif j==4: base=[white,np.array([.72,.60,.43]),np.array([.62,.63,.61]),np.array([.36,.35,.33])][seed%4]; point=base*.86
    elif j==5: base=white; point=[seal,np.array([.40,.40,.40]),np.array([.46,.33,.23])][seed%3]
    elif j==6: base=np.array([.77,.70,.57]); point=[seal,seal*.70,np.array([.36,.30,.26])][seed%3]
    else: base=[blue,black,brown,np.array([.26,.23,.21])][seed%4]; point=base*.65
    def paint(mask,color,texture=.035,shade=True):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade: c=c*light[...,None]
        c=np.clip(c+texture*(.65*tex+.35*strands)[...,None],0,1)
        a=np.clip(mask,0,1)[...,None]
        im=im*(1-a)+c*a
    # Torso and chest.
    body=ellipse(x,y,.50,.98,.31 if cat else .38,.46)
    paint(body,base,.055 if longfur else .025)
    chest=ellipse(x,y,.50,.94,.15 if cat else .20,.29)*body
    if j in [0,1,2,3,5,7]: paint(chest,white,.04)
    # Optional limbs visible in wider views.
    if family==1:
        for cx in [.36,.64]:
            leg=ellipse(x,y,cx,1.25,.065 if cat else .09,.35)
            paint(leg,base,.04)
            paint(ellipse(x,y,cx,1.49,.08,.10)*leg,
                  white if j in [0,1,2,3,5,7] else point,.025)
    # Ear geometry.
    if cat:
        ear_top=.115 if j!=4 else .20
        for side in [-1,1]:
            cx=.5+side*.20
            pts=[(cx-side*.10,.43),(cx+side*.10,.40),(cx+side*.035,ear_top)]
            em=triangle(x,y,pts)
            paint(em,point if j!=4 else base,.055 if longfur else .025)
            inner=triangle(x,y,[(cx-side*.055,.37),(cx+side*.055,.355),(cx+side*.022,ear_top+.065)])
            paint(inner,np.array([.44,.31,.29]) if j==4 else point*.8,.012)
    else:
        for side in [-1,1]:
            cx=.5+side*.245
            if (seed%3==0 and j in [1,7]) or (seed%7==0 and j==3):
                em=triangle(x,y,[(cx-side*.095,.39),(cx+side*.075,.36),(cx+side*.035,.12)])
                paint(em,base*.72,.022)
            else:
                em=triangle(x,y,[(cx-side*.12,.26),(cx+side*.11,.35),(cx+side*.07,.61)])
                paint(em,base*.65,.025)
                fold=triangle(x,y,[(cx-side*.08,.28),(cx+side*.09,.35),(cx+side*.025,.43)])
                paint(fold,base*.90,.02)
    # Head, furred outline, and coat markings.
    rx={0:.285,1:.27,2:.27,3:.25,4:.305,5:.285,6:.235,7:.29}[j]
    ry={0:.29,1:.27,2:.29,3:.31,4:.28,5:.29,6:.27,7:.26}[j]
    rad=((x-.5)/rx)**2+((y-.48)/ry)**2
    if longfur:
        radial=np.arctan2(y-.48,x-.5)
        rad+=.025*strands+.027*np.sin(57*radial+2*tex)
    head=smooth(1-rad,.05)
    basefield=np.broadcast_to(base,(N,N,3)).copy()
    # Spherical facial lighting.
    face_light=.83+.18*np.sqrt(np.clip(1-rad,0,1))+.10*(.5-x)
    basefield*=face_light[...,None]
    paint(head,basefield,.065 if longfur else .025)
    if j in [2,5,6]:
        rmask=((x-.5)/(.23 if j!=6 else .21))**2+((y-.51)/(.24 if j!=6 else .25))**2
        mask=np.clip((1.30-rmask)/.7,0,1)*head
        if j==5 and seed%4!=0:
            # Ragdoll's common inverted white V.
            blaze=smooth(.09+np.maximum(y-.40,0)*.46-np.abs(x-.5),.035)
            mask*=1-blaze
        if j==2 and seed%5==0:
            mask*=1-.45*ellipse(x,y,.5,.65,.12,.10)
        paint(mask,point,.05 if longfur else .025)
    if j==0:
        if seed%4!=0:
            patch=ellipse(x,y,.5+(-1 if seed%2 else 1)*.15,.43,.14,.19)*head
            paint(patch,point,.025)
    if j in [1,3,7] and seed%3!=1:
        blaze=smooth(.035+.075*np.maximum(y-.45,0)-np.abs(x-.5),.018)*head
        paint(blaze,white,.025)
    if j in [1,3,7] and seed%4==2:
        brindle=(.5+.5*np.sin(60*x+20*y+2*tex))**6
        paint(head*.45*brindle,base*.4,.025)
    # Eyes: orbital shadow, almond outline, iris, pupil and reflections.
    ey=.46 if j!=4 else .48
    ex=.111 if cat else .125
    ew=.064 if cat else .047
    eh=.042 if cat else .031
    if j==4: ew=.071; eh=.061; ex=.115
    for side in [-1,1]:
        cx=.5+side*ex
        paint(ellipse(x,y,cx,ey,.086 if cat else .073,.064),point*.65,.012)
        eye=ellipse(x,y,cx,ey,ew,eh,.06)
        paint(eye,np.array([.06,.055,.045]),0)
        if cat:
            iris=np.array([.29,.53,.67]) if j!=4 else np.array([.62,.43,.13])
            if j==4 and seed%3==2: iris=np.array([.43,.52,.30])
        else: iris=np.array([.30,.22,.13])
        ir=ellipse(x,y,cx,ey,ew*.72,eh*.85,.08)*eye
        paint(ir,iris,.01)
        pupil=ellipse(x,y,cx,ey,ew*(.18 if cat and seed%3 else .40),eh*.77,.08)
        paint(pupil*eye,np.array([.018,.019,.019]),0)
        glint=ellipse(x,y,cx-.012,ey-.012,.009,.008,.1)
        paint(glint*eye,np.array([.9,.92,.90]),0,False)
        if not cat:
            brow=ellipse(x,y,cx,ey-.067,.065,.025)*head
            paint(brow,base*1.08,.02)
    # Muzzle and nose.
    my=.625 if not cat else (.596 if j!=4 else .574)
    if not cat:
        muzz=ellipse(x,y,.5,my,.18 if j!=1 else .15,.12)
        mc=point if j==3 else (white*.88 if j in [0,1,7] and seed%3!=1 else base*.75)
        paint(muzz,mc,.026)
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.073,my+.035,.079,.065),mc*.92,.021)
        nose=ellipse(x,y,.5,my-.035,.075,.048)
        paint(nose,np.array([.075,.068,.062]),.012)
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.035,my-.028,.014,.010),np.array([.018,.015,.014]),0)
        paint(ellipse(x,y,.48,my-.06,.027,.007),np.array([.27,.25,.23]),.005)
        mouth=ellipse(x,y,.5,my+.079,.105,.014)
        paint(mouth,np.array([.12,.09,.08]),.005)
        if seed%5==0:
            paint(ellipse(x,y,.51,my+.135,.056,.072),np.array([.63,.31,.33]),.012)
    else:
        mc=base*.97 if j in [4,5] else point*1.35
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.045,my+.016,.070,.051),mc,.035)
        nose=triangle(x,y,[(.465,my-.025),(.535,my-.025),(.50,my+.012)],.01)
        nc=np.array([.45,.26,.24]) if j in [4,5] else np.array([.12,.085,.075])
        paint(nose,nc,.01)
        paint(ellipse(x,y,.5,my+.033,.008,.028),point*.45,0)
        # Fine whiskers, analytically specified.
        for side in [-1,1]:
            for q in range(3):
                slope=(-.22+.20*q)*side
                dist=np.abs(y-(my+.025+q*.009+slope*(x-(.5+side*.05))))
                valid=(side*(x-.5)>.055)&(side*(x-.5)<.22)
                whisk=smooth(.0018-dist,.003)*valid
                paint(whisk*.40,np.array([.85,.84,.77]),0,False)
    if family==2:
        # Coat-only studies use the same breed coat palette, with fixed
        # spatial arrangements, no network-based selection.
        zz=(.52+.12*tex+.06*strands)
        im=np.broadcast_to(base,(N,N,3)).copy()
        if j in [2,5,6]:
            mask=ellipse(XX,YY,.5,.5,.30,.35,.7)
            if j==5: mask*=1-smooth(.10+.3*np.maximum(YY-.4,0)-np.abs(XX-.5),.07)
            im=im*(1-mask[...,None])+point*mask[...,None]
        elif j==0:
            mask=ellipse(XX,YY,.25,.30,.24,.30,.15)
            im=im*(1-mask[...,None])+point*mask[...,None]
        elif j in [1,3,7]:
            mask=smooth(.09-np.abs(XX-.5),.08)
            im=im*(1-mask[...,None])+white*mask[...,None]
            if j==3:
                mask=ellipse(XX,YY,.5,.68,.23,.16,.4)
                im=im*(1-mask[...,None])+point*mask[...,None]
        im=np.clip(im*(.91+.13*YY[...,None])+.065*(tex+.35*strands)[...,None],0,1)
    # Shared camera exposure, blur and sensor noise.
    exposure=.88+.24*rng.random()
    im=np.clip(im*exposure,0,1)
    im=gaussian_filter(im,(.35+(seed%4)*.15,.35+(seed%4)*.15,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
images=[]; labels=[]; families=[]; seeds=[]
for family,count in [(0,32),(1,16),(2,16)]:
    for seed in range(count):
        for j in range(8):
            images.append(ns["render"](j,seed,family))
            labels.append(j); families.append(family); seeds.append(seed)
images=np.stack(images)
for b in range(len(images)//16):
    np.save(f"/work/probes_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
np.savez("/work/probe_manifest.npz",labels=labels,families=families,seeds=seeds)
print("Created",len(images),"fixed probes in 32 batches.")
print("Input range:",images.min(),images.max())
print("Family 0: batches 00–15; family 1: 16–23; family 2: 24–31.")
