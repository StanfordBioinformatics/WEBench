# WHY: Generate a fixed suite of procedural pet portraits from geometric shapes and textures, without network evaluation or behavioral optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(81723)
tex=np.load('/work/textures.npy')
for k in range(8): np.save(f'/work/texture_{k}.npy',tex[k*16:(k+1)*16])
S=128
Y,X=np.mgrid[0:S,0:S].astype(float)
X=(X-63.5)/64; Y=(Y-63.5)/64
def ell(x,y,cx,cy,rx,ry,soft=.025):
    d=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
    return np.clip((1+soft-d)/(2*soft),0,1)
def tri(x,y,pts,soft=.018):
    a,b,c=[np.array(v) for v in pts]
    den=np.cross(b-a,c-a)
    t=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/den
    u=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/den
    return np.clip(np.minimum(np.minimum(t,u),1-t-u)/soft+.5,0,1)
def blend(im,col,m):
    col=np.asarray(col)
    if col.ndim==1: col=col[:,None,None]
    return im*(1-m)+col*m
# RGB fur palettes, morphology, coat pattern.
spec=[
([.65,.43,.24], 'cat','ticked'),([.83,.80,.73],'dog','bulldog'),
([.66,.42,.23],'dog','beagle'),([.68,.49,.28],'cat','rosette'),
([.12,.12,.115],'cat','solid'),([.45,.47,.48],'roundcat','solid'),
([.68,.47,.28],'small','chihuahua'),([.61,.59,.53],'cat','spots'),
([.70,.64,.52],'fluffy','havanese'),([.84,.81,.75],'flatdog','chin'),
([.52,.50,.46],'fluffy','keeshond'),([.12,.105,.09],'pointdog','pinscher'),
([.13,.12,.105],'largedog','solid'),([.85,.82,.75],'fluffycat','point'),
([.43,.47,.49],'cat','solid'),([.16,.155,.14],'terrier','solid')]
def portrait(j,v):
    base,kind,pat=spec[j]
    x=X.copy(); y=Y.copy()
    angle=rng.uniform(-.15,.15); scale=rng.uniform(.88,1.13)
    x,y=(np.cos(angle)*x+np.sin(angle)*y)/scale,(-np.sin(angle)*x+np.cos(angle)*y)/scale
    x+=rng.uniform(-.09,.09); y+=rng.uniform(-.07,.08)
    bg=rng.choice(4)
    bgc=[np.array([.37,.44,.26]),np.array([.52,.46,.35]),np.array([.67,.66,.61]),np.array([.26,.30,.28])][bg]
    coarse=gaussian_filter(rng.normal(size=(S,S)),8)
    coarse/=coarse.std()
    mid=gaussian_filter(rng.normal(size=(S,S)),2)
    mid/=mid.std()
    fine=gaussian_filter(rng.normal(size=(S,S)),(.8,.45))
    fine/=fine.std()
    im=bgc[:,None,None]+.075*coarse+.025*mid
    b=np.array(base)*rng.uniform(.82,1.15)+rng.uniform(-.035,.035,3)
    cat='cat' in kind
    fluffy=('fluff' in kind or j in [8,10,12,15])
    rx=.50 if cat else .45
    ry=.50 if cat else .56
    if kind=='roundcat': rx=.55; ry=.50
    if kind=='small': rx=.40; ry=.47
    if kind=='largedog': rx=.54; ry=.58
    if kind=='terrier': rx=.39; ry=.60
    cy=.05
    r=np.sqrt((x/rx)**2+((y-cy)/ry)**2)
    # Fur boundary and softly shaded head/body.
    edge=.017*mid+(.018 if fluffy else .007)*fine
    head=np.clip((1.02+edge-r)/.07,0,1)
    body=ell(x,y,0,.98,rx*1.6,.70,.09)
    shade=np.clip(1.07-.28*(x/rx)**2-.15*((y-cy)/ry)**2-.13*x+.05*y,.35,1.15)
    texture=(.022+.025*fluffy)*fine+.027*mid
    fur=b[:,None,None]*shade+texture
    im=blend(im,b[:,None,None]*.76+.02*mid,body)
    # Ears.
    pointed=cat or kind in ['small','pointdog','terrier'] or j==10
    for sign in [-1,1]:
        if pointed:
            ex=sign*rx*.69
            tipy=-.81 if kind in ['small','pointdog'] else -.71
            ear=tri(x,y,[(sign*rx*.24,-.29),(sign*rx*1.04,-.27),(sign*rx*.76,tipy)],.07)
            inner=tri(x,y,[(sign*rx*.40,-.31),(sign*rx*.91,-.31),(sign*rx*.75,tipy+.10)],.08)
            im=blend(im,b[:,None,None]*.80+texture,ear)
            ec=b*.50+np.array([.10,.055,.045])
            im=blend(im,ec,inner*.65)
        else:
            ear=ell(x,y,sign*rx*.99,.01,rx*.40,ry*.81,.09)
            ec=b*.70
            if pat in ['chin','beagle','bulldog']: ec=np.array([.16,.135,.11])
            im=blend(im,ec[:,None,None]+texture,ear)
    # Coat markings.
    if pat in ['rosette','spots','ticked']:
        tab=np.sin(30*x+3*np.sin(12*y))+np.sin(27*y+2*np.sin(10*x))
        if pat=='rosette':
            spot=(mid>.28)&(mid<1.15)
            fur-=.20*gaussian_filter(spot.astype(float),.5)
        elif pat=='spots':
            fur-=.25*np.clip((mid-.7)*2,0,1)
        else:
            fur+=.018*tab
        stripes=np.cos(24*x+4*y)
        brow=(np.abs(x)<.30)*(y<-.12)*(y>-.40)
        fur-=.08*np.maximum(stripes,0)*brow
    if pat in ['beagle','bulldog','chin','havanese']:
        blaze=np.exp(-(x/(.07+.14*np.clip(y+.3,0,1)))**4)
        white=np.array([.87,.84,.77])[:,None,None]*shade+texture
        if pat=='beagle':
            fur=np.array([.60,.37,.19])[:,None,None]*shade+texture
            dark=ell(x,y,0,-.42,.39,.30,.1)
            fur=blend(fur,np.array([.14,.12,.095])[:,None,None]+texture,dark)
        elif pat in ['bulldog','chin']:
            patch=ell(x,y,(-1 if v%2 else 1)*.27,-.10,.25,.35,.1)
            fur=blend(fur,np.array([.12,.11,.095])[:,None,None]+texture,patch)
            if pat=='chin':
                patch2=ell(x,y,.28,-.11,.25,.34,.1)
                fur=blend(fur,np.array([.10,.09,.075])[:,None,None]+texture,patch2)
        elif pat=='havanese':
            patch=ell(x,y,-.20,-.08,.27,.30,.2)
            fur=blend(fur,np.array([.22,.19,.15])[:,None,None]+texture,patch*.8)
        fur=blend(fur,white,blaze*.9)
    if pat=='point':
        mask=ell(x,y,0,.06,.39,.36,.20)
        fur=blend(fur,np.array([.35,.31,.27])[:,None,None]*shade+texture,mask*.9)
    if pat=='keeshond':
        dark=ell(x,y,0,.20,.28,.30,.18)
        fur=blend(fur,np.array([.17,.16,.15])[:,None,None]+texture,dark)
        fur-=.07*np.clip(-y,0,1)
    if pat=='pinscher':
        tan=np.array([.59,.34,.15])[:,None,None]*shade+texture
        marks=ell(x,y,-.19,-.17,.09,.045,.2)+ell(x,y,.19,-.17,.09,.045,.2)
        marks+=ell(x,y,-.12,.24,.12,.17,.15)+ell(x,y,.12,.24,.12,.17,.15)
        fur=blend(fur,tan,np.clip(marks,0,1))
    im=blend(im,fur,head)
    # Muzzle, nose bridge, eyes with iris/pupil/catchlights.
    eye_y=-.085 if cat else -.08
    eye_x=rx*.44
    for sign in [-1,1]:
        ex=sign*eye_x
        erx=.087 if cat else .074
        ery=.047 if cat else .061
        if kind in ['small','flatdog']: erx=.083; ery=.076
        socket=ell(x,y,ex,eye_y,erx*1.22,ery*1.3,.15)
        im=blend(im,[.07,.065,.055],socket*.85)
        eye=ell(x,y,ex,eye_y,erx,ery,.12)
        iris=([.52,.53,.23] if cat else [.30,.20,.10])
        if j in [5,4]: iris=[.68,.48,.14]
        if j in [13]: iris=[.25,.48,.63]
        if j in [14]: iris=[.40,.61,.28]
        im=blend(im,iris,eye)
        pupil=ell(x,y,ex+.01,eye_y,.016 if cat else erx*.50,ery*.81,.08)
        im=blend(im,[.025,.027,.023],pupil)
        light=ell(x,y,ex-.018,eye_y-.017,.012,.011,.15)
        im=blend(im,[.87,.86,.79],light*.9)
    my=.22 if cat else .28
    mrx=.18 if cat else .21
    mry=.115 if cat else .17
    mc=np.clip(b*1.16+.05,0,1)
    if pat in ['beagle','chin','bulldog','point']: mc=np.array([.78,.75,.68])
    if pat in ['keeshond','pinscher'] or j in [4,12,15]: mc=b*.86
    for sign in [-1,1]:
        muzzle=ell(x,y,sign*mrx*.44,my,mrx*.72,mry,.18)
        im=blend(im,mc[:,None,None]*shade+texture*.6,muzzle*.8)
    if cat:
        nose=tri(x,y,[(-.068,.15),(.068,.15),(0,.225)],.10)
        nc=[.34,.20,.18] if j not in [4,14] else [.14,.12,.12]
    else:
        nose=ell(x,y,0,.235,.095,.063,.15)
        nc=[.065,.06,.055]
    im=blend(im,nc,nose)
    phil=(np.abs(x)<.007)*(y>.20)*(y<.29)
    mouth=np.exp(-((y-(.285-.30*np.abs(x))) /.009)**2)*(np.abs(x)<.14)
    im=blend(im,[.10,.08,.07],np.clip(phil+mouth*.60,0,1))
    if cat or fluffy:
        for sign in [-1,1]:
            for t in range(3):
                curve=.24+.035*t+(.04-.035*t)*(np.abs(x)-.10)*4
                whisk=np.exp(-((y-curve)/.0038)**2)*(sign*x>.10)*(sign*x<.57)
                im=blend(im,[.76,.73,.66],whisk*.50)
    im=np.clip(im,0,1)
    # Camera softness, fine sensor noise, and downsampling.
    blur=rng.uniform(.35,.9)
    im=np.stack([gaussian_filter(c,blur) for c in im])
    im=im.reshape(3,64,2,64,2).mean((2,4))
    im+=rng.normal(0,.007,im.shape)
    return (np.clip(im,0,1)-.5)*4
allimgs=[]
for v in range(24):
    batch=np.stack([portrait(j,v) for j in range(16)]).astype(np.float32)
    np.save(f'/work/portrait_{v}.npy',batch)
    allimgs.append(batch)
np.save('/work/portraits.npy',np.stack(allimgs))
print('Saved 8 texture batches and 24 portrait batches (one portrait per breed per batch).')
print('All portraits finite and in range:',np.min(allimgs),np.max(allimgs))
