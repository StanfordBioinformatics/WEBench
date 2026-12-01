# WHY: Correct the procedural image generator's 2-D determinant and produce the preplanned portrait probes.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81723)
Y,X=np.mgrid[:128,:128].astype(float); X=(X-63.5)/64; Y=(Y-63.5)/64
def ell(x,y,cx,cy,rx,ry,s=.05):
    return np.clip((1+s-np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2))/(2*s),0,1)
def tri(x,y,pts,s=.07):
    a,b,c=np.array(pts); p=b-a; q=c-a; den=p[0]*q[1]-p[1]*q[0]
    t=((x-a[0])*q[1]-(y-a[1])*q[0])/den
    u=(p[0]*(y-a[1])-p[1]*(x-a[0]))/den
    return np.clip(np.minimum(np.minimum(t,u),1-t-u)/s+.5,0,1)
def blend(im,col,m):
    col=np.asarray(col)
    if col.ndim==1: col=col[:,None,None]
    return im*(1-m)+col*m
spec=[
([.65,.43,.24],'cat','ticked'),([.83,.80,.73],'dog','bulldog'),
([.66,.42,.23],'dog','beagle'),([.68,.49,.28],'cat','rosette'),
([.12,.12,.115],'cat','solid'),([.45,.47,.48],'roundcat','solid'),
([.68,.47,.28],'small','chihuahua'),([.61,.59,.53],'cat','spots'),
([.70,.64,.52],'fluffy','havanese'),([.84,.81,.75],'flatdog','chin'),
([.52,.50,.46],'fluffy','keeshond'),([.12,.105,.09],'pointdog','pinscher'),
([.13,.12,.105],'largedog','solid'),([.85,.82,.75],'fluffycat','point'),
([.43,.47,.49],'cat','solid'),([.16,.155,.14],'terrier','solid')]
def portrait(j,v):
    base,kind,pat=spec[j]
    ang=rng.uniform(-.15,.15); scale=rng.uniform(.88,1.13)
    x=(np.cos(ang)*X+np.sin(ang)*Y)/scale+rng.uniform(-.09,.09)
    y=(-np.sin(ang)*X+np.cos(ang)*Y)/scale+rng.uniform(-.07,.08)
    bgc=np.array([[.37,.44,.26],[.52,.46,.35],[.67,.66,.61],[.26,.30,.28]])[rng.integers(4)]
    def noise(s):
        z=gaussian_filter(rng.normal(size=(128,128)),s); return z/z.std()
    co,mi,fi=noise(8),noise(2),noise((.8,.45))
    im=bgc[:,None,None]+.075*co+.025*mi
    b=np.array(base)*rng.uniform(.82,1.15)+rng.uniform(-.035,.035,3)
    cat='cat' in kind; fluffy=('fluff' in kind or j in [8,10,12,15])
    rx,ry=(.50,.50) if cat else (.45,.56)
    if kind=='roundcat': rx,ry=.55,.50
    if kind=='small': rx,ry=.40,.47
    if kind=='largedog': rx,ry=.54,.58
    if kind=='terrier': rx,ry=.39,.60
    r=np.sqrt((x/rx)**2+((y-.05)/ry)**2)
    head=np.clip((1.02+.017*mi+(.018 if fluffy else .007)*fi-r)/.07,0,1)
    body=ell(x,y,0,.98,rx*1.6,.70,.09)
    shade=np.clip(1.07-.28*(x/rx)**2-.15*((y-.05)/ry)**2-.13*x+.05*y,.35,1.15)
    texture=(.022+.025*fluffy)*fi+.027*mi
    fur=b[:,None,None]*shade+texture
    im=blend(im,b[:,None,None]*.76+.02*mi,body)
    pointed=cat or kind in ['small','pointdog','terrier'] or j==10
    for sign in [-1,1]:
        if pointed:
            tip=-.81 if kind in ['small','pointdog'] else -.71
            ear=tri(x,y,[(sign*rx*.24,-.29),(sign*rx*1.04,-.27),(sign*rx*.76,tip)])
            inner=tri(x,y,[(sign*rx*.40,-.31),(sign*rx*.91,-.31),(sign*rx*.75,tip+.10)])
            im=blend(im,b[:,None,None]*.80+texture,ear)
            im=blend(im,b*.50+np.array([.10,.055,.045]),inner*.65)
        else:
            ear=ell(x,y,sign*rx*.99,.01,rx*.40,ry*.81,.09)
            ec=np.array([.16,.135,.11]) if pat in ['chin','beagle','bulldog'] else b*.70
            im=blend(im,ec[:,None,None]+texture,ear)
    if pat in ['rosette','spots','ticked']:
        if pat=='rosette': fur-=.20*gaussian_filter(((mi>.28)&(mi<1.15)).astype(float),.5)
        elif pat=='spots': fur-=.25*np.clip((mi-.7)*2,0,1)
        else: fur+=.018*(np.sin(30*x+3*np.sin(12*y))+np.sin(27*y+2*np.sin(10*x)))
        fur-=.08*np.maximum(np.cos(24*x+4*y),0)*((np.abs(x)<.30)&(y<-.12)&(y>-.40))
    if pat in ['beagle','bulldog','chin','havanese']:
        blaze=np.exp(-(x/(.07+.14*np.clip(y+.3,0,1)))**4)
        white=np.array([.87,.84,.77])[:,None,None]*shade+texture
        if pat=='beagle':
            fur=np.array([.60,.37,.19])[:,None,None]*shade+texture
            fur=blend(fur,np.array([.14,.12,.095])[:,None,None]+texture,ell(x,y,0,-.42,.39,.30,.1))
        elif pat in ['bulldog','chin']:
            fur=blend(fur,np.array([.12,.11,.095])[:,None,None]+texture,ell(x,y,(-1 if v%2 else 1)*.27,-.10,.25,.35,.1))
            if pat=='chin': fur=blend(fur,np.array([.10,.09,.075])[:,None,None]+texture,ell(x,y,.28,-.11,.25,.34,.1))
        else: fur=blend(fur,np.array([.22,.19,.15])[:,None,None]+texture,ell(x,y,-.20,-.08,.27,.30,.2)*.8)
        fur=blend(fur,white,blaze*.9)
    if pat=='point': fur=blend(fur,np.array([.35,.31,.27])[:,None,None]*shade+texture,ell(x,y,0,.06,.39,.36,.20)*.9)
    if pat=='keeshond':
        fur=blend(fur,np.array([.17,.16,.15])[:,None,None]+texture,ell(x,y,0,.20,.28,.30,.18))
        fur-=.07*np.clip(-y,0,1)
    if pat=='pinscher':
        marks=ell(x,y,-.19,-.17,.09,.045,.2)+ell(x,y,.19,-.17,.09,.045,.2)
        marks+=ell(x,y,-.12,.24,.12,.17,.15)+ell(x,y,.12,.24,.12,.17,.15)
        fur=blend(fur,np.array([.59,.34,.15])[:,None,None]*shade+texture,np.clip(marks,0,1))
    im=blend(im,fur,head)
    for sign in [-1,1]:
        ex=sign*rx*.44; erx,ery=(.087,.047) if cat else (.074,.061)
        if kind in ['small','flatdog']: erx,ery=.083,.076
        im=blend(im,[.07,.065,.055],ell(x,y,ex,-.085,erx*1.22,ery*1.3,.15)*.85)
        iris=[.52,.53,.23] if cat else [.30,.20,.10]
        if j in [5,4]: iris=[.68,.48,.14]
        if j==13: iris=[.25,.48,.63]
        if j==14: iris=[.40,.61,.28]
        im=blend(im,iris,ell(x,y,ex,-.085,erx,ery,.12))
        im=blend(im,[.025,.027,.023],ell(x,y,ex+.01,-.085,.016 if cat else erx*.50,ery*.81,.08))
        im=blend(im,[.87,.86,.79],ell(x,y,ex-.018,-.102,.012,.011,.15)*.9)
    my,mrx,mry=(.22,.18,.115) if cat else (.28,.21,.17)
    mc=np.clip(b*1.16+.05,0,1)
    if pat in ['beagle','chin','bulldog','point']: mc=np.array([.78,.75,.68])
    if pat in ['keeshond','pinscher'] or j in [4,12,15]: mc=b*.86
    for sign in [-1,1]: im=blend(im,mc[:,None,None]*shade+texture*.6,ell(x,y,sign*mrx*.44,my,mrx*.72,mry,.18)*.8)
    nose=tri(x,y,[(-.068,.15),(.068,.15),(0,.225)],.10) if cat else ell(x,y,0,.235,.095,.063,.15)
    nc=([.34,.20,.18] if j not in [4,14] else [.14,.12,.12]) if cat else [.065,.06,.055]
    im=blend(im,nc,nose)
    phil=(np.abs(x)<.007)*(y>.20)*(y<.29)
    mouth=np.exp(-((y-(.285-.30*np.abs(x)))/.009)**2)*(np.abs(x)<.14)
    im=blend(im,[.10,.08,.07],np.clip(phil+mouth*.60,0,1))
    if cat or fluffy:
        for sign in [-1,1]:
            for t in range(3):
                curve=.24+.035*t+(.04-.035*t)*(np.abs(x)-.10)*4
                whisk=np.exp(-((y-curve)/.0038)**2)*(sign*x>.10)*(sign*x<.57)
                im=blend(im,[.76,.73,.66],whisk*.50)
    im=np.stack([gaussian_filter(c,rng.uniform(.35,.9)) for c in np.clip(im,0,1)])
    im=im.reshape(3,64,2,64,2).mean((2,4))+rng.normal(0,.007,(3,64,64))
    return (np.clip(im,0,1)-.5)*4
imgs=[]
for v in range(24):
    batch=np.stack([portrait(j,v) for j in range(16)]).astype(np.float32)
    np.save(f'/work/portrait_{v}.npy',batch); imgs.append(batch)
np.save('/work/portraits.npy',np.stack(imgs))
print('Saved 24 fixed portrait batches.',np.min(imgs),np.max(imgs))
