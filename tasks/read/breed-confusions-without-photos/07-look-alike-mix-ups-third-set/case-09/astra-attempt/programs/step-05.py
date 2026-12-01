# WHY: Build a fixed, independently specified probe bank from breed appearance traits.
# No network is evaluated here, and no parameters depend on network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
Path("/work/probes").mkdir(exist_ok=True)
N=160
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
breeds=["Basset Hound","Beagle","Birman","English Cocker Spaniel",
        "English Setter","Persian","Ragdoll","Siamese"]

def noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-8)

def render(j,seed):
    r=np.random.default_rng(seed)
    cat=j in (2,5,6,7)
    bgidx=r.integers(0,4)
    bg=np.array([[.45,.51,.32],[.63,.58,.49],[.35,.39,.43],[.76,.73,.68]])[bgidx]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=noise(r,12)[...,None]*.075+noise(r,2)[...,None]*.018
    im+=(Y-.5)[...,None]*r.uniform(-.15,.15)
    # Fixed nuisance distribution: portraits and upper-body views, mild pose and illumination.
    portrait=(seed%4==0)
    scale=r.uniform(.86,1.12)*(1.17 if portrait else 1.)
    cx=r.uniform(.43,.57); cy=r.uniform(.36,.45)
    theta=r.uniform(-.13,.13)
    xx=((X-cx)*np.cos(theta)+(Y-cy)*np.sin(theta))/scale
    yy=(-(X-cx)*np.sin(theta)+(Y-cy)*np.cos(theta))/scale
    light=r.uniform(-.22,.22)
    fine=noise(r,.45); med=noise(r,1.2); coarse=noise(r,4)
    longfur=cat and j!=7 or j in (3,4)
    fur=gaussian_filter(r.normal(size=(N,N)),(2.2 if longfur else .55,.4))
    fur=fur/(fur.std()+1e-8)
    edge=noise(r,1.3)*(.007 if longfur else .0018)
    white=np.array([.86,.83,.77])*r.uniform(.94,1.08)
    black=np.array([.085,.075,.068])*r.uniform(.7,1.4)
    tan=np.array([.57,.35,.17])*r.uniform(.8,1.22)
    cream=np.array([.79,.71,.56])*r.uniform(.94,1.07)
    point=np.array([.20,.145,.12])
    if r.random()<.35:
        point=np.array([.33,.34,.35])
    point*=r.uniform(.7,1.25)
    if j==5:
        pc=r.integers(0,5)
        base=[white,np.array([.57,.58,.58]),np.array([.73,.48,.27]),
              np.array([.37,.34,.32]),np.array([.77,.70,.58])][pc]
    elif j==3:
        cc=r.integers(0,5)
        base=[np.array([.62,.37,.14]),black,np.array([.75,.54,.29]),
              np.array([.26,.16,.10]),white][cc]
    else:
        base=cream if cat else white
    def blend(a,color,texture=.025,shade=None):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        else: c=c.copy()
        c+=(texture*(.55*fur+.3*fine+.15*med))[...,None]
        if shade is not None: c*=shade[...,None]
        a=np.clip(a,0,1)
        im=im*(1-a[...,None])+c*a[...,None]
    def ell(dx,dy,rx,ry,soft=.009):
        d=np.sqrt(((xx-dx)/rx)**2+((yy-dy)/ry)**2)
        return np.clip((1-d+edge)/soft+.5,0,1),d
    # Torso, chest and paws.
    body,bod=ell(0,.36,.19 if cat else .22,.33)
    bc=np.broadcast_to(base,(N,N,3)).copy()
    if j in (0,1):
        bc[:]=white
        saddle=(np.abs(xx)>.105)|(yy>.50)
        bc[saddle]=black
        bc[(np.abs(xx)>.15)&(yy<.24)]=tan
    if j==4:
        bc[:]=white
        fleck=noise(r,.5)>.65
        bc[fleck]=black
        patch=noise(r,8)>1.1
        bc[patch]=black
    blend(body,bc,.04 if longfur else .018,1-.16*np.minimum(bod,1)**2+light*xx)
    if cat and j in (2,6,7):
        chest,_=ell(0,.23,.14,.20)
        blend(chest*.85,white if j in (2,6) else cream,.03)
    for side in (-1,1):
        paw,_=ell(side*.105,.56,.055,.105)
        blend(paw,white if j in (0,1,2,4,6) else base,.025)
    # Head shape and coat.
    if cat:
        rx,ry={2:(.164,.173),5:(.184,.166),6:(.174,.183),7:(.139,.175)}[j]
    else:
        rx,ry={0:(.164,.195),1:(.163,.174),3:(.147,.178),4:(.145,.197)}[j]
    if cat:
        # Triangular pointed ears, with rounded silhouettes from signed edge softness.
        for side in (-1,1):
            ecx=side*rx*.75
            ey=-ry*.70
            h=ry*(.73 if j==7 else .60)
            width=rx*(.55 if j==7 else .49)
            t=(yy-(ey-h))/h
            ear=np.clip((np.minimum(t,1-t)*2*width-np.abs(xx-ecx)+edge)/.006+.5,0,1)
            ear*=((t>=0)&(t<=1))
            blend(ear,point if j!=5 else base,.028)
            inner=np.clip((np.minimum(t-.22,.92-t)*1.4*width-np.abs(xx-ecx))/.008+.5,0,1)
            inner*=((t>.22)&(t<.92))
            blend(inner*.5,np.array([.48,.32,.30]),.012)
    else:
        for side in (-1,1):
            ex=side*rx*.97
            ecy={0:.10,1:.025,3:.10,4:.075}[j]
            ery={0:.24,1:.135,3:.23,4:.17}[j]
            erx={0:.064,1:.074,3:.085,4:.067}[j]
            ear,ed=ell(ex,ecy,erx,ery)
            ecolor=tan*.76 if j in (0,1) else (base*.7 if j==3 else black)
            blend(ear,ecolor,.065 if j in (3,4) else .025,
                  1-.20*np.minimum(ed,1)**2)
    head,hd=ell(0,0,rx,ry)
    if cat and j==7:
        taper=1-.29*np.clip(yy/ry,0,1)
        hd=np.sqrt((xx/(rx*taper))**2+(yy/ry)**2)
        head=np.clip((1-hd+edge)/.01+.5,0,1)
    hc=np.broadcast_to(base,(N,N,3)).copy()
    if j in (2,6,7):
        hc[:]=cream if j==7 else white
        mask=np.exp(-((xx/(rx*.85))**2+((yy+.006)/(ry*.79))**2)*1.25)
        mask=np.clip(mask*1.9,0,1)
        if j==6:
            blaze=np.clip((.016+.43*np.maximum(yy+ry*.45,0)-np.abs(xx))/.018+.5,0,1)
            mask*=1-blaze*(.85 if seed%5 else .35)
        hc=hc*(1-mask[...,None])+point*mask[...,None]
    if j in (0,1):
        hc[:]=tan
        # A white blaze broadens into the muzzle; dark temples flank it.
        dark=(np.abs(xx)>rx*.64)&(yy<.035)
        hc[dark]=black*.85+tan*.15
        blaze=np.clip((.019+.35*np.maximum(yy+.025,0)-np.abs(xx))/.014+.5,0,1)
        hc=hc*(1-blaze[...,None])+white*blaze[...,None]
    if j==4:
        hc[:]=white
        spots=(noise(r,.6)>.9)
        hc[spots]=black*.9+white*.1
        patch=((xx+rx*.51)**2/(rx*.48)**2+(yy+.012)**2/(ry*.6)**2)<1
        hc[patch]=black
        if seed%3==0:
            hc[(np.abs(xx)>rx*.55)&(yy<0)]=tan*.65
    shade=1-.23*np.minimum(hd,1)**2+light*(xx/rx)*.28
    blend(head,hc,.052 if longfur else .018,shade)
    # Muzzle: rounded cat cheeks, broad hound snout, longer setter snout.
    my=.070 if cat else (.105 if j in (0,4) else .081)
    mrx=.081 if cat else (.087 if j in (0,1) else .073)
    mry=.047 if cat else .074
    if j==5: my=.052; mrx=.078; mry=.047
    mc=(point*.80 if j in (2,7) else
        white if j in (0,1,4,6) else base*.95)
    for side in (-1,1):
        muzzle,md=ell(side*mrx*.30,my,mrx*.67,mry)
        blend(muzzle,mc,.017,1-.12*np.minimum(md,1)**2)
    # Eyes, eyelids, irises and highlights.
    ey=-.018 if cat else -.010
    ex=rx*(.48 if cat else .47)
    for side in (-1,1):
        erx=.027 if cat else .021
        ery=.019 if cat else (.014 if j==0 else .017)
        eye,ed=ell(side*ex,ey,erx*1.18,ery*1.3,.04)
        blend(eye,np.array([.085,.075,.07]),.002)
        iris,idd=ell(side*ex,ey,erx*.86,ery*.91,.05)
        ic=np.array([.21,.51,.72]) if j in (2,6,7) else (np.array([.65,.45,.16]) if cat else np.array([.28,.18,.10]))
        blend(iris,ic,.006,1-.3*np.minimum(idd,1)**2)
        pupil,_=ell(side*ex,ey,erx*(.23 if cat else .48),ery*.83,.06)
        blend(pupil,np.array([.025,.022,.020]),0)
        glint,_=ell(side*ex-.006,ey-.006,.004,.004,.15)
        blend(glint,np.array([.94,.94,.91]),0)
        if j==0:
            lid=np.exp(-((yy-(ey+.019))/.006)**2-((xx-side*ex)/.030)**4)
            blend(lid*.65,np.array([.43,.27,.23]),.002)
    # Nose and mouth.
    ny=my-.009 if cat else my+.013
    nose,_=ell(0,ny,.023 if cat else .034,.015 if cat else .024,.04)
    nc=np.array([.47,.28,.27]) if j in (5,6) else np.array([.06,.045,.04])
    blend(nose,nc,.004)
    mouth=np.exp(-(xx/.0035)**2-((yy-(ny+.019))/.022)**4)
    blend(mouth*.72,np.array([.09,.07,.065]),.001)
    if cat:
        for side in (-1,1):
            for q in range(3):
                line_y=my+.015+q*.012+side*xx*(q-1)*.15
                line=np.exp(-((yy-line_y)/.0011)**2)
                line*=((side*xx>.025)&(side*xx<.15))
                blend(line*.30,white,0)
    im*=r.uniform(.87,1.12)
    im+=r.normal(0,.006,(N,N,3))
    im=np.clip(im,0,1)
    # Anti-aliased reduction, followed by a fixed range of optical softness.
    im=gaussian_filter(im,(.55,.55,0))
    coords=np.meshgrid(np.linspace(.75,N-1.75,64),np.linspace(.75,N-1.75,64),indexing="ij")
    small=np.stack([map_coordinates(im[:,:,c],coords,order=1) for c in range(3)],axis=0)
    small=gaussian_filter(small,(0,r.uniform(.10,.40),r.uniform(.10,.40)))
    return ((small-.5)/.25).astype(np.float32)

bank=np.stack([[render(j,37001+k*101) for k in range(64)] for j in range(8)])
np.save("/work/probes/all.npy",bank)
for b in range(32):
    # Each execution batch has two fixed variants from every breed.
    batch=bank[:,2*b:2*b+2].reshape(16,3,64,64)
    np.save(f"/work/probes/batch{b:02d}.npy",batch)
np.save("/work/probes/breeds.npy",np.array(breeds))
print("Saved fixed bank",bank.shape,"range",bank.min(),bank.max())
print("Batch ordering: two images each of units 0,1,2,3,4,5,6,7.")
# Text-only geometry check; this does not inspect network behavior.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    print("\n",breeds[j],"(illustration luminance)")
    z=(bank[j,0].mean(0)*.25+.5).reshape(32,2,32,2).mean((1,3))
    for row in z: print("".join(chars[np.clip((row*9).astype(int),0,9)]))
