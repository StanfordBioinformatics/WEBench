# WHY: Construct a fixed complementary probe family from general coat and silhouette descriptions, without network feedback or optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(286194)
N=128
yy,xx=np.mgrid[:N,:N];X=(xx+.5)/N;Y=(yy+.5)/N
colors=np.array([[.48,.28,.14],[.58,.34,.16],[.63,.46,.27],[.065,.068,.07],
[.43,.46,.49],[.67,.48,.31],[.57,.56,.51],[.35,.23,.18],
[.88,.87,.81],[.81,.78,.72],[.74,.46,.22],[.70,.59,.42],
[.86,.83,.76],[.37,.43,.47],[.76,.48,.25],[.78,.71,.58]])
cats={2,3,4,6,9,12,13,15}
fluffy={8,9,10,12}
def ns(sig, anis=None):
    a=gaussian_filter(rng.normal(size=(N,N)),sig if anis is None else anis)
    return a/(a.std()+1e-9)
def sigmoid(a,s=.02):return 1/(1+np.exp(np.clip(a/s,-50,50)))
def ell(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2-1
def tri(x,y,p):
    ds=[]
    for a,b in zip(p,p[1:]+p[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        ds.append(((x-a[0])*dy-(y-a[1])*dx)/(np.hypot(dx,dy)+1e-9))
    d=np.array(ds)
    return sigmoid(np.minimum(d.max(0),(-d).max(0)),.004)
for v in range(16):
    batch=[]
    for j in range(16):
        col=colors[j]*rng.uniform(.88,1.12)
        cat=j in cats
        a=ns(.5); b=ns(1.8); c=ns(7); d=ns(3,anis=(2.5,.45))
        fur=.024*a+.025*b+.025*c+(.035 if j in fluffy else .016)*d
        coat=np.broadcast_to(col,(N,N,3)).copy()+fur[...,None]
        if j in {0,1,7}:
            patches=ns(10)
            white=sigmoid(patches+.05,.10)
            brown=1-white
            coat=white[...,None]*np.array([.87,.85,.79])+brown[...,None]*col+fur[...,None]
            if j in {0,1}:
                black=sigmoid(ns(14)-1.15,.12)*brown
                coat=coat*(1-black[...,None])+black[...,None]*np.array([.10,.105,.10])
            else:
                speckles=sigmoid(ns(1.1)-1.2,.12)*white*.65
                coat=coat*(1-speckles[...,None])+col*speckles[...,None]
        if j in {2,6}:
            # Irregular spots/rosettes plus longer stripes.
            spotfield=ns(1.7 if v%2 else 2.6)
            if j==2:
                rings=np.exp(-((spotfield-1.0)/.35)**2)
                pat=rings*.75
            else:pat=sigmoid(1.05-spotfield,.12)
            stripes=np.maximum(np.sin(45*X+8*ns(8)),0)**10
            coat-=((.20 if j==2 else .23)*pat+.06*stripes)[...,None]
        if j in {12,15}:
            point=ns(15)
            dark=sigmoid(point-.35,.20)
            coat=coat*(1-dark[...,None]*.70)+np.array([.27,.24,.23])*dark[...,None]*.70
        if j==14:
            white=sigmoid(.58-Y+.10*ns(8),.025)
            coat=coat*(1-white[...,None])+.88*white[...,None]
        # First four variations are texture-only, next twelve include side-view bodies.
        if v<4:
            im=coat.copy()
        else:
            bg=np.array([[.35,.42,.22],[.57,.48,.37],[.64,.65,.61],[.31,.40,.46]])[v%4]
            im=np.broadcast_to(bg,(N,N,3)).copy()+ns(12)[...,None]*.08+ns(2)[...,None]*.015
            scale=rng.uniform(.85,1.12)
            x=(X-.5)/scale+.5;y=(Y-.52)/scale+.52
            fuzzy=(.055 if j in fluffy else .015)*ns(.7)
            body=sigmoid(ell(x,y,.48,.57,.29,.17 if cat else .21)+fuzzy,.045)
            neck=sigmoid(ell(x,y,.72,.45,.095,.20)+fuzzy,.05)
            head=sigmoid(ell(x,y,.76,.32,.115 if cat else .12,.12 if cat else .15)+fuzzy,.05)
            muzzle=sigmoid(ell(x,y,.86,.37,.07 if cat else .10,.045 if cat else .065),.06)
            mask=np.maximum.reduce([body,neck,head,muzzle])
            for lx in [.29,.40,.63,.71]:
                leg=sigmoid(ell(x,y,lx,.77,.035 if cat else .043,.19 if j!=0 else .12),.06)
                mask=np.maximum(mask,leg)
            if cat or j in {5,10,14}:
                for ex in [.70,.79]:
                    mask=np.maximum(mask,tri(x,y,[(ex-.035,.26),(ex,.13),(ex+.05,.25)]))
            else:
                ear=sigmoid(ell(x,y,.71,.38,.052,.16 if j==0 else .10),.05)
                mask=np.maximum(mask,ear)
            tail=np.exp(-((y-(.50-.45*np.maximum(.22-x,0)))/.035)**2)*sigmoid(x-.22,.01)*sigmoid(.07-x,.01)
            mask=np.maximum(mask,tail)
            shading=np.clip(1-.20*((y-.49)/.36)**2+.04*ns(8),.55,1.1)
            animal=coat*shading[...,None]
            if j in {12,15}:
                points=sigmoid(ell(x,y,.78,.33,.14,.12),.05)
                animal=animal*(1-.7*points[...,None])+np.array([.25,.22,.20])*.7*points[...,None]
            if j==11:
                points=sigmoid(ell(x,y,.85,.36,.10,.09),.05)
                animal=animal*(1-.8*points[...,None])+.07*.8*points[...,None]
            im=im*(1-mask[...,None])+animal*mask[...,None]
            eye=sigmoid(ell(x,y,.80,.30,.012,.012),.08)*head
            nose=sigmoid(ell(x,y,.91 if not cat else .90,.36,.018,.017),.08)*muzzle
            im=im*(1-np.maximum(eye,nose)[...,None])+.025*np.maximum(eye,nose)[...,None]
        if v%4==1:im=gaussian_filter(im,(.6,.6,0))
        if v%4==2:im=gaussian_filter(im,(1,1,0))
        im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
        im=im.reshape(64,2,64,2,3).mean((1,3))
        batch.append(((im-.5)/.25).transpose(2,0,1))
    np.save(f"/work/probes/coats_{v:02d}.npy",np.array(batch,np.float32))
print("Built 256 fixed coat/silhouette probes.")
