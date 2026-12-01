# WHY: Summarize EXECUTE results and construct fixed procedural portraits from general appearance knowledge, without fitting.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
outs=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,13)])
print("Texture diagnostic: class, wins, mean centered logit, maximum margin")
cen=outs-outs.mean(axis=1,keepdims=True)
for j in range(16):
    other=outs.copy();other[:,j]=-np.inf
    print(j,int(np.sum(outs.argmax(1)==j)),round(cen[:,j].mean(),3),
          round(np.max(outs[:,j]-other.max(1)),3))
# Palette, ear type, head aspect, muzzle size, coat style.
cfg=[
([.60,.37,.19],"point",.83,.42,"ticked"),
([.68,.48,.24],"point",.91,.43,"spots"),
([.40,.43,.46],"point",1.05,.43,"plain"),
([.51,.29,.12],"drop",.90,.58,"plain"),
([.86,.84,.76],"drop",1.03,.63,"fluff"),
([.53,.53,.49],"point",1.03,.55,"maskfluff"),
([.54,.34,.16],"drop",1.05,.65,"maskfluff"),
([.10,.09,.08],"point",.75,.58,"tan"),
([.67,.57,.41],"fold",1.05,.39,"mask"),
([.83,.80,.73],"point",.95,.43,"pointswhite"),
([.60,.32,.17],"drop",1.10,.68,"blaze"),
([.88,.87,.82],"point",1.02,.59,"fluff"),
([.12,.12,.11],"point",.86,.70,"beard"),
([.78,.72,.59],"point",.80,.43,"points"),
([.68,.54,.49],"large",.85,.40,"wrinkle"),
([.27,.28,.28],"fold",1.10,.57,"blaze"),
]
rng=np.random.default_rng(92381)
S=128
yy,xx=np.mgrid[0:S,0:S]/2
def ell(cx,cy,rx,ry): return ((xx-cx)/rx)**2+((yy-cy)/ry)**2
def triangle(p0,p1,p2):
    terms=[]
    for p,q in [(p0,p1),(p1,p2),(p2,p0)]:
        terms.append((xx-p[0])*(q[1]-p[1])-(yy-p[1])*(q[0]-p[0]))
    t=np.stack(terms)
    return ((t>=0).all(0)|(t<=0).all(0)).astype(float)
imgs=[]
for rep in range(16):
    for j,(base,ear,aspect,mu,style) in enumerate(cfg):
        cat=j in [0,1,2,9,13,14]
        cx=32+rng.uniform(-3,3);cy=33+rng.uniform(-2,2)
        scale=rng.uniform(.86,1.10)
        rx=17.5*aspect*scale;ry=20*scale
        if j==8:ry*=.88
        base=np.array(base)+rng.normal(0,.025,3)
        noise=rng.normal(size=(S,S))
        coarse=gaussian_filter(noise,3);coarse/=coarse.std()
        fine=gaussian_filter(noise,(1.4,.4));fine/=fine.std()
        back=np.array([[.37,.43,.29],[.58,.53,.44],[.39,.43,.45],[.70,.66,.58]])[rep%4]
        im=np.broadcast_to(back,(S,S,3)).copy()
        bgtex=gaussian_filter(rng.normal(size=(S,S)),5);bgtex/=bgtex.std()
        im+=bgtex[:,:,None]*rng.uniform(.025,.08)
        light=(.93+.14*(cx-xx)/rx+.13*(cy-yy)/ry)
        tex=(.03*fine+.025*coarse)
        if style in ["fluff","maskfluff","beard","pointswhite"]:tex*=1.9
        if style=="wrinkle":tex*=.35
        coat=np.broadcast_to(base,(S,S,3)).copy()
        coat=coat*light[:,:,None]+tex[:,:,None]
        if style=="ticked": coat+=.035*np.sin(xx*2.9+yy*.8)[:,:,None]
        if style=="spots":
            spots=expit(7*(gaussian_filter(noise,1.7)/gaussian_filter(noise,1.7).std()-.75))
            coat-=.25*spots[:,:,None]
        # Painter alpha-composites analytic masks; this is image construction, not a network.
        def paint(col,alpha):
            nonlocal_dummy=None
            a=np.clip(alpha,0,1)[:,:,None]
            im[:]=im*(1-a)+np.asarray(col)*a
        body=expit(9*(1-ell(cx,66,rx*1.35,ry*1.3)))
        paint(coat*.90,body)
        for sg in [-1,1]:
            if ear in ["point","large"]:
                k=1.35 if ear=="large" else 1
                tip=(cx+sg*rx*.80,cy-ry*(1.32 if cat else 1.22)*k)
                p1=(cx+sg*rx*1.0,cy-ry*.28)
                p2=(cx+sg*rx*.12,cy-ry*.62)
                em=gaussian_filter(triangle(tip,p1,p2),.7)
                ec=coat*.80
                if style in ["points","pointswhite","tan","mask","maskfluff"]:
                    ec=coat*.35
                paint(ec,em)
                if cat:
                    mid=np.mean([tip,p1,p2],axis=0)
                    pts=[tuple(mid+.70*(np.array(p)-mid)) for p in [tip,p1,p2]]
                    inn=gaussian_filter(triangle(*pts),.6)
                    paint(np.array([.48,.32,.30])*(.8 if style.startswith("points") else 1),inn*.65)
            else:
                erx=rx*(.33 if ear=="fold" else .42)
                ery=ry*(.40 if ear=="fold" else .86)
                em=expit(10*(1-ell(cx+sg*rx*.88,cy-ry*(.44 if ear=="fold" else .02),erx,ery)))
                ec=coat*(.48 if style in ["mask","blaze","maskfluff"] else .72)
                paint(ec,em)
        radial=ell(cx,cy,rx,ry)
        edge=coarse*.035 if "fluff" in style or style=="beard" else coarse*.008
        face=expit(20*(1-radial+edge))
        paint(coat,face)
        if style in ["points","pointswhite","mask","maskfluff"]:
            mask=expit(10*(1-ell(cx,cy+ry*.03,rx*.72,ry*.67)))*face
            dark=np.array([.16,.12,.10]) if style.startswith("points") else np.array([.13,.12,.105])
            paint(dark[None,None,:]*light[:,:,None]+tex[:,:,None]*.5,mask*.92)
        if style=="blaze":
            eyezones=np.maximum(expit(15*(1-ell(cx-rx*.43,cy-ry*.14,rx*.38,ry*.38))),
                                expit(15*(1-ell(cx+rx*.43,cy-ry*.14,rx*.38,ry*.38))))
            paint(coat*.32,eyezones*face*.8)
            stripe=expit(5*((rx*.13+(yy-cy)*.10)-np.abs(xx-cx)))*face
            paint(np.array([.83,.81,.75])+tex[:,:,None],stripe)
        if style=="tan":
            for sg in [-1,1]:
                patch=expit(10*(1-ell(cx+sg*rx*.46,cy-ry*.27,rx*.23,ry*.14)))
                paint(np.array([.60,.34,.15])+tex[:,:,None],patch*face)
        if style=="pointswhite":
            white=expit(8*((yy-cy)*.50+rx*.1-np.abs(xx-cx)))*face
            paint(np.array([.86,.84,.78])+tex[:,:,None],white)
        # Rounded muzzle pads.
        my=cy+ry*(.34 if cat else .36)
        mc=base*.95+.08
        if style in ["points","mask","maskfluff"]:mc=np.array([.17,.15,.13])
        if style in ["blaze","pointswhite","fluff"]:mc=np.array([.88,.85,.77])
        if style=="tan":mc=np.array([.58,.32,.14])
        for sg in [-1,1]:
            pad=expit(12*(1-ell(cx+sg*rx*mu*.33,my,rx*mu*.64,ry*(.20 if cat else .27))))
            paint(mc[None,None,:]*light[:,:,None]+tex[:,:,None]*.65,pad*face*.90)
        if style=="beard":
            beard=expit(8*(1-ell(cx,my+ry*.15,rx*.54,ry*.40)))
            paint(coat*1.2,beard*.8)
        # Eyes with dark lids, iris, pupil, and catchlight.
        ey=cy-ry*(.18 if cat else .15)
        ex=rx*(.43 if cat else .44)
        iris=np.array([.44,.52,.24]) if cat else np.array([.28,.18,.10])
        if j in [9,13]:iris=np.array([.34,.57,.69])
        if j==2:iris=np.array([.69,.43,.11])
        for sg in [-1,1]:
            ecx=cx+sg*ex
            eye=expit(20*(1-ell(ecx,ey,rx*.19,ry*.105)))
            paint(np.array([.045,.035,.025]),eye)
            ir=expit(18*(1-ell(ecx,ey,rx*.115,ry*.088)))
            paint(iris,ir)
            pupil=expit(18*(1-ell(ecx,ey,rx*(.032 if cat else .065),ry*.080)))
            paint(np.array([.015,.012,.01]),pupil)
            glint=expit(20*(1-ell(ecx-.45,ey-.45,.38,.40)))
            paint(np.array([.92,.93,.90]),glint)
        ny=my-ry*.02
        nose=expit(20*(1-ell(cx,ny,rx*(.12 if cat else .20),ry*(.07 if cat else .12))))
        paint(np.array([.12,.065,.055]) if cat else np.array([.035,.03,.025]),nose)
        mouthline=np.exp(-((yy-(ny+ry*.14+.05*np.abs(xx-cx)))/.38)**2)
        mouthline*=np.exp(-((xx-cx)/(rx*.35))**6)
        paint(np.array([.09,.065,.05]),mouthline*.8)
        if style=="wrinkle":
            wr=np.sin(yy*2.0+.035*(xx-cx)**2)
            region=expit(2*(ey-3-yy))*face
            im+=.035*wr[:,:,None]*region[:,:,None]
        if cat:
            for sg in [-1,1]:
                for dy in [-2,0,2]:
                    line=np.exp(-((yy-(my+dy+sg*.10*(xx-cx)))/.20)**2)
                    line*=((sg*(xx-cx)>rx*.25)&(sg*(xx-cx)<rx*1.05))
                    paint(np.array([.75,.72,.65]),line*.4)
        im=gaussian_filter(im,(rng.uniform(.35,.8),rng.uniform(.35,.8),0))
        im=im.reshape(64,2,64,2,3).mean((1,3))
        im=np.clip(im*rng.uniform(.9,1.1),0,1)
        imgs.append((im.transpose(2,0,1)-.5)*4)
arr=np.array(imgs,dtype=np.float64)
np.save("/work/portraits.npy",arr)
for r in range(16):np.save(f"/work/portrait_{r:02}.npy",arr[r*16:(r+1)*16])
print("Fixed portraits:",arr.shape,"order: 16 repetitions, each classes 0 through 15.")
