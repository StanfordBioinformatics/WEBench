# WHY: Render a second predetermined synthetic image family using geometry and appearance knowledge only.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
coats=np.array([[.81,.76,.64],[.57,.33,.16],[.37,.40,.43],[.66,.47,.29],
 [.63,.40,.20],[.78,.76,.70],[.44,.43,.40],[.58,.39,.18],
 [.11,.10,.09],[.10,.11,.11],[.79,.51,.23],[.72,.62,.43],
 [.37,.40,.43],[.87,.86,.80],[.65,.53,.47],[.73,.60,.37]])
cats={0,2,12,14}; fluffy={0,4,6,7,9,10,13,15}
def render(j,rep):
    r=np.random.default_rng(192800+100*j+rep)
    n=96
    yy,xx=np.mgrid[:n,:n]
    zoom=r.uniform(1.05,1.45)
    u=(xx-(n-1)/2)/(n/2)*zoom
    v=-(yy-(n-1)/2)/(n/2)*zoom-.15
    yaw=r.uniform(-.38,.38); pitch=r.uniform(-.12,.12)
    Ry=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    Rx=np.array([[1,0,0],[0,np.cos(pitch),-np.sin(pitch)],[0,np.sin(pitch),np.cos(pitch)]])
    rot=Ry@Rx
    org=np.stack([u,v,np.full_like(u,4)],-1)@rot.T
    direction=np.array([0,0,-1.])@rot.T
    tex=r.normal(size=(48,48,48))
    tex=gaussian_filter(tex,.5)
    tex/=tex.std()
    coarse=gaussian_filter(r.normal(size=(24,24,24)),1)
    coarse/=coarse.std()
    bgcols=[(.24,.32,.16),(.50,.43,.35),(.55,.60,.58),(.28,.34,.39)]
    bg=np.array(bgcols[rep%4])
    noise=gaussian_filter(r.normal(size=(n,n)),3)
    noise/=noise.std()
    im=np.broadcast_to(bg,(n,n,3)).copy()+noise[:,:,None]*.06
    zbuf=np.full((n,n),np.inf)
    light=np.array([-.5,.7,1.4]); light/=np.linalg.norm(light)
    coat=coats[j]*r.uniform(.9,1.1)
    def pigment(p,part):
        c=np.broadcast_to(coat,p.shape).copy()
        x,y,z=np.moveaxis(p,-1,0)
        if j==0 and part in {'head','ear','muzzle'}:
            mask=np.clip(1.6-((x/.59)**2+((y-.05)/.65)**2),0,1)
            if part=='ear': mask=np.ones_like(x)*.8
            c*=1-.63*mask[:,:,None]
        if j in {1,7,11} and part in {'head','muzzle'}:
            mask=np.exp(-((x/.5)**4+((y+.2)/.45)**4))
            c*=1-.78*mask[:,:,None]
        if j==1 and part=='body':
            c+=.3*np.exp(-(x/.17)**2)[:,:,None]
        if j==5:
            pattern=np.sin(x*29+np.sin(y*19))*np.cos(y*22+z*17)
            if part in {'ear','head'}:
                mark=(x<-.05)|((y>.1)&(x<.25))
            else: mark=pattern>.27
            c=np.where(mark[:,:,None],np.array([.26,.16,.105]),c)
        if j==6:
            band=.5+.5*np.sin(y*9+z*6+x*3)
            c*=.55+.65*band[:,:,None]
            if part=='head':
                patch=np.exp(-((x/.4)**2+((y-.1)/.35)**2))
                c*=1-.5*patch[:,:,None]
        if j==8:
            marks=(np.abs(x)>.18)&(y<.05)
            if part in {'muzzle','body'}:
                c=np.where(marks[:,:,None],np.array([.48,.26,.10]),c)
        return np.clip(c,0,1)
    def ell(center,radii,part='head',color=None,angle=0,gloss=0):
        nonlocal im,zbuf
        ca,sa=np.cos(angle),np.sin(angle)
        rotz=np.array([[ca,-sa,0],[sa,ca,0],[0,0,1.]])
        q=(org-np.array(center))@rotz
        d=direction@rotz
        rad=np.array(radii)
        a=np.sum((d/rad)**2)
        b=2*np.sum(q*d/(rad**2),axis=-1)
        cc=np.sum((q/rad)**2,axis=-1)-1
        disc=b*b-4*a*cc
        t=(-b-np.sqrt(np.maximum(disc,0)))/(2*a)
        visible=(disc>0)&(t>0)&(t<zbuf)
        pos=org+t[:,:,None]*direction
        local=(pos-np.array(center))@rotz
        normal=(local/(rad**2))@rotz.T
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)+1e-12
        diff=np.maximum(normal@light,0)
        illum=.38+.62*diff
        if color is None:
            c=pigment(pos,part)
            coords=np.moveaxis((pos+1.5)*12, -1,0)
            f=map_coordinates(tex,coords,order=1,mode='wrap')
            z=map_coordinates(coarse,coords*.45,order=1,mode='wrap')
            amp=.13 if j in fluffy else .07
            if j==14: amp=.025
            hair=np.sin((pos[:,:,1]*74+pos[:,:,0]*19)+f*2)
            illum=illum*(1+amp*f+.05*z+.03*hair)
        else: c=np.broadcast_to(np.array(color),pos.shape)
        spec=np.maximum(normal@((light-direction)/np.linalg.norm(light-direction)),0)**32
        out=np.clip(c*illum[:,:,None]+gloss*spec[:,:,None],0,1)
        im=np.where(visible[:,:,None],out,im)
        zbuf=np.where(visible,t,zbuf)
    cat=j in cats
    wide=.67 if cat or j in {6,10,11,13} else .57
    tall=.64 if cat or j==11 else .76
    ell((0,-1.0,-.2),(.78,.94,.5),'body')
    ell((-.42,-1.15,.15),(.20,.65,.23),'body')
    ell((.42,-1.15,.15),(.20,.65,.23),'body')
    upright=cat or j in {3,6,8,10,13}
    for sign in [-1,1]:
        if upright:
            ell((sign*.48,.67,-.02),(.20,.46,.17),'ear',angle=-sign*.24)
            inner=np.clip(coat*.60+np.array([.09,.01,.01]),0,1)
            ell((sign*.48,.68,.11),(.10,.28,.035),'ear',color=inner,angle=-sign*.24)
        else:
            eh=.63 if j in {4,15} else .45
            ell((sign*.62,-.02,.0),(.24,eh,.20),'ear',angle=sign*.13)
    ell((0,.10,0),(wide,tall,.53),'head')
    # The forward-projecting muzzle gives longer-faced dogs a distinct profile.
    mz=.34 if cat or j==11 else .47
    mh=.20 if cat or j==11 else .25
    ell((-.15,-.18,mz),(.25,mh,.23),'muzzle')
    ell((.15,-.18,mz),(.25,mh,.23),'muzzle')
    ey=.28
    for sign in [-1,1]:
        ell((sign*.28,ey,.45),(.143,.105,.095),color=(.045,.035,.025),gloss=.15)
        ec=(.24,.16,.06)
        if j==0: ec=(.22,.43,.65)
        if j==2: ec=(.64,.39,.10)
        if j==12: ec=(.27,.41,.17)
        ell((sign*.28,ey,.523),(.085,.080,.037),color=ec,gloss=.1)
        ell((sign*.28,ey,.555),(.028 if cat else .050,.065,.015),color=(.01,.012,.01),gloss=.7)
    ell((0,-.105,mz+.225),(.12 if cat else .17,.078 if cat else .11,.075),
        color=(.07,.055,.05),gloss=.4)
    ell((0,-.35,mz+.08),(.15,.025,.02),color=(.10,.075,.06))
    # A fixed range of camera contrast and softness, chosen before any execution.
    im=gaussian_filter(im,(.35,.35,0))
    inds=(np.arange(64)+.5)*n/64-.5
    gy,gx=np.meshgrid(inds,inds,indexing='ij')
    im=np.stack([map_coordinates(im[:,:,c],[gy,gx],order=1,mode='nearest') for c in range(3)],-1)
    im=im*r.uniform(.9,1.18)+r.uniform(-.025,.035,(1,1,3))
    im+=r.normal(0,.008,(64,64,1))
    return np.transpose((np.clip(im,0,1)-.5)/.25,(2,0,1)).astype(np.float32)
A=np.array([render(j,rep) for rep in range(16) for j in range(16)])
np.save('/work/rendered.npy',A)
for b in range(16): np.save(f'/work/rendered_{b:02d}.npy',A[16*b:16*(b+1)])
print('Saved',A.shape,'range',A.min(),A.max())
