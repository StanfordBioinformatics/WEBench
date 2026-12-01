# WHY: Summarize completed EXECUTE measurements and generate a fixed, non-adaptive set of geometric image probes; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
outs=[]
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files)
    outs.append(z["source__outputs"])
O=np.concatenate(outs)
for g in groups:
    wins=np.asarray(g)[O[:,g].argmax(axis=1)]
    print("group",g,"winner counts",[(c,int((wins==c).sum())) for c in g])
print("global winner counts",np.bincount(O.argmax(axis=1),minlength=12))
rng=np.random.default_rng(19021)
y,x=np.mgrid[:64,:64].astype(float)
def ellipse(cx,cy,rx,ry):
    return np.clip((1-((x-cx)/rx)**2-((y-cy)/ry)**2)*6+.5,0,1)
def triangle(a,b,c):
    q=[]
    for u,v in [(a,b),(b,c),(c,a)]:
        q.append((x-u[0])*(v[1]-u[1])-(y-u[1])*(v[0]-u[0]))
    m=((q[0]>=0)&(q[1]>=0)&(q[2]>=0))|((q[0]<=0)&(q[1]<=0)&(q[2]<=0))
    return gaussian_filter(m.astype(float),.55)
colours=np.array([[.08,.075,.07],[.38,.42,.46],[.72,.40,.18],[.86,.81,.68],
                  [.64,.48,.42],[.94,.92,.87],[.30,.20,.13],[.58,.58,.55]])
backgrounds=np.array([[.25,.37,.20],[.60,.57,.53],[.18,.22,.28],[.79,.76,.68]])
imgs=[]
for variant,bg in enumerate(backgrounds):
    for geom in range(2):
        for ci,colour in enumerate(colours):
            noise=gaussian_filter(rng.normal(size=(64,64)),1.2)
            noise=noise/(noise.std()+1e-12)
            im=np.broadcast_to(bg[:,None,None],(3,64,64)).copy()+.035*noise
            fur=gaussian_filter(rng.normal(size=(64,64)),[.45,1.1,2.,.7][variant])
            fur=fur/(fur.std()+1e-12)
            shade=(.07*fur+.07*(32-x)/32-.04*(y-25)/32)
            def paint(mask,c,tex=0.):
                nonlocal_dummy=None
                im[:]=im*(1-mask)[None,:,:]+(np.asarray(c)[:,None,None]+tex)*mask[None,:,:]
            paint(ellipse(32,61,20,24),colour,shade)
            earheight=[7,1][geom]
            left=triangle((13,30),(12,earheight),(29,24))
            right=triangle((35,24),(52,earheight),(51,30))
            paint(np.maximum(left,right),colour*.83,shade)
            paint(triangle((16,24),(15,earheight+6),(25,24)),colour*.6+np.array([.15,.06,.06]))
            paint(triangle((39,24),(49,earheight+6),(48,24)),colour*.6+np.array([.15,.06,.06]))
            paint(ellipse(32,32,21 if geom==0 else 17,19 if geom==0 else 23),colour,shade)
            if ci in [2,3,5,6]:
                muzzlecolour=np.minimum(colour*.35+.6,.95)
            else:
                muzzlecolour=np.minimum(colour*1.3+.06,.95)
            paint(ellipse(32,42 if geom==0 else 46,11 if geom==0 else 10,8 if geom==0 else 13),muzzlecolour,shade*.6)
            if ci==6:
                paint(np.maximum(ellipse(22,27,5,3),ellipse(42,27,5,3)),[.65,.39,.19],shade*.4)
            eye_y=29 if geom==0 else 26
            eye_dx=10 if geom==0 else 8
            for ex in [32-eye_dx,32+eye_dx]:
                paint(ellipse(ex,eye_y,4.5,3.2),[.04,.035,.03])
                paint(ellipse(ex,eye_y,2.7,2.6),[.47,.48,.24] if geom==0 else [.30,.21,.12])
                paint(ellipse(ex,eye_y,.95 if geom==0 else 1.7,2.2),[.02,.02,.015])
                paint(ellipse(ex-.7,eye_y-.8,.65,.6),[.9,.9,.86])
            nose_y=39 if geom==0 else 47
            paint(triangle((27,nose_y-2),(37,nose_y-2),(32,nose_y+3)),[.10,.07,.065])
            mouth=(np.abs(y-(nose_y+5))<.65)&(np.abs(x-32)<5)
            paint(gaussian_filter(mouth.astype(float),.45),[.18,.13,.11])
            imgs.append(np.clip(im,0,1)*4-2)
imgs=np.asarray(imgs,dtype=np.float32)
np.save("/work/fixed_faces.npy",imgs)
for b in range(4):
    np.save(f"/work/faces_{b}.npy",imgs[16*b:16*(b+1)])
print("Saved",imgs.shape,"fixed geometric probes.")
