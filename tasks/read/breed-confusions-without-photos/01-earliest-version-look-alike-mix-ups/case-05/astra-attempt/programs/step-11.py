# WHY: Construct fixed analytic portrait-pattern diagnostics for EXECUTE.
# This is image generation only: no model evaluation, optimization, or fitted labels.
import numpy as np
from scipy.ndimage import gaussian_filter
Y,X=np.mgrid[:64,:64].astype(float)
def ellipse(cx,cy,rx,ry,soft=1.0):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/soft+.5,0,1)
def polygon(points,soft=.7):
    pts=np.asarray(points,float)
    orient=np.sign(sum(pts[i,0]*pts[(i+1)%len(pts),1]-pts[(i+1)%len(pts),0]*pts[i,1] for i in range(len(pts))))
    dist=np.full((64,64),np.inf)
    for a,b in zip(pts,np.roll(pts,-1,axis=0)):
        cross=(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0])
        dist=np.minimum(dist,orient*cross/np.linalg.norm(b-a))
    return np.clip(dist/soft+.5,0,1)
def render(kind,pattern,fur,seed):
    rng=np.random.default_rng(seed)
    dx=rng.uniform(-2,2); dy=rng.uniform(-1.5,1.5)
    cx=32+dx; cy=33+dy
    bg=np.array([[.39,.43,.32],[.49,.42,.34],[.48,.49,.50],[.29,.35,.30]])[seed%4]
    img=bg[:,None,None]+gaussian_filter(rng.normal(size=(3,64,64)),(0,5,5))*.18
    z=rng.normal(size=(64,64))
    fine=gaussian_filter(z,.45); fine/=fine.std()
    if fur:
        tex=gaussian_filter(z,(2.3,.45)); tex/=tex.std()
        tex=.065*tex+.025*fine
    else:
        tex=.021*fine+.024*gaussian_filter(z,2)/gaussian_filter(z,2).std()
    def paint(mask,color,textured=False,shade=None):
        nonlocal img
        col=np.asarray(color,float)
        if col.ndim==1: col=col[:,None,None]+np.zeros((3,64,64))
        if textured: col=col+tex[None,:,:]
        if shade is not None: col=col*shade[None,:,:]
        img=img*(1-mask)+np.clip(col,0,1)*mask
    if kind=="round":
        rx,ry=21,22
        ears=[[(cx-19,cy-11),(cx-18,cy-27),(cx-4,cy-17)],
              [(cx+19,cy-11),(cx+18,cy-27),(cx+4,cy-17)]]
    elif kind=="narrow":
        rx,ry=17,21
        ears=[[(cx-16,cy-7),(cx-23,cy-29),(cx-3,cy-18)],
              [(cx+16,cy-7),(cx+23,cy-29),(cx+3,cy-18)]]
    elif kind=="largeears":
        rx,ry=17,19
        ears=[[(cx-15,cy-3),(cx-26,cy-29),(cx-5,cy-18)],
              [(cx+15,cy-3),(cx+26,cy-29),(cx+5,cy-18)]]
    elif kind=="droopy":
        rx,ry=19,19
        ears=[]
    else: # compact upright ears
        rx,ry=20,21
        ears=[[(cx-19,cy-8),(cx-17,cy-28),(cx-5,cy-17)],
              [(cx+19,cy-8),(cx+17,cy-28),(cx+5,cy-17)]]
    colors={
      "point":([.79,.73,.62],[.20,.15,.12]),
      "blaze":([.85,.83,.76],[.22,.19,.18]),
      "white":([.83,.81,.75],[.73,.70,.64]),
      "gray":([.49,.48,.46],[.39,.37,.35]),
      "tan":([.67,.48,.30],[.63,.43,.25]),
      "orange":([.74,.45,.20],[.65,.36,.15]),
      "blackwhite":([.84,.83,.78],[.10,.10,.10]),
      "graytan":([.61,.43,.24],[.28,.29,.32])
    }
    base,dark=map(np.asarray,colors[pattern])
    body=ellipse(cx,63,24 if fur else 18,24,1.8 if fur else .8)
    bodycol=dark if pattern=="graytan" else base
    paint(body,bodycol,True)
    for ear in ears:
        em=polygon(ear,1.2 if fur else .6)
        paint(em,dark if pattern in ("point","blaze","blackwhite") else base,True)
        ep=np.asarray(ear); centroid=ep.mean(0)
        inner=polygon(centroid+(ep-centroid)*.57,.8)
        paint(inner,[.40,.28,.25])
    if kind=="droopy":
        for side in [-1,1]:
            paint(ellipse(cx+side*19,cy+2,8,22,1.5),dark,True)
    head=ellipse(cx,cy,rx,ry,2.2 if fur else .9)
    if fur:
        edge=gaussian_filter(rng.normal(size=(64,64)),.6)
        head=np.clip(head+.16*edge*np.sin(np.pi*head),0,1)
    radial=np.sqrt(np.clip(1-((X-cx)/(rx*1.12))**2-((Y-cy)/(ry*1.12))**2,0,1))
    shading=.78+.22*radial+.035*(cx-X)/rx
    coat=base[:,None,None]+np.zeros((3,64,64))
    if pattern in ("point","blaze"):
        pm=ellipse(cx,cy+3,rx*.82,ry*.76,3)
        coat=coat*(1-pm)+dark[:,None,None]*pm
        if pattern=="blaze":
            white=polygon([(cx,cy-13),(cx-14,cy+18),(cx+14,cy+18)],2)
            coat=coat*(1-white)+np.array([.87,.85,.79])[:,None,None]*white
    elif pattern=="blackwhite":
        patches=np.maximum(ellipse(cx-11,cy-3,12,18,1),ellipse(cx+11,cy-3,12,18,1))
        stripe=np.clip((5.5+.12*(Y-cy)-np.abs(X-cx))/1.4,0,1)
        patches*=1-stripe
        coat=coat*(1-patches)+dark[:,None,None]*patches
    elif pattern=="graytan":
        cap=np.clip((cy-9-Y)/3,0,1)
        coat=coat*(1-cap)+dark[:,None,None]*cap
    paint(head,coat,True,shading)
    eye_y=cy-3
    eye_sep=8.0 if kind in ("narrow","largeears") else 9.0
    for side in [-1,1]:
        ex=cx+side*eye_sep
        paint(ellipse(ex,eye_y,4.3,3.3,.6),[.12,.10,.09])
        paint(ellipse(ex,eye_y-.1,3.25,2.45,.5),[.50,.54,.52] if pattern in ("point","blaze") else [.42,.33,.19])
        paint(ellipse(ex,eye_y,1.15 if kind in ("round","narrow") else 2.4,2.3,.45),[.025,.025,.025])
        paint(ellipse(ex-.8,eye_y-.8,.8,.65,.35),[.91,.91,.88])
    muzzle_y=cy+(8 if kind in ("round","droopy") else 10)
    mcolor=base*.9
    if pattern=="point": mcolor=dark*1.16
    if pattern in ("blaze","blackwhite"): mcolor=np.array([.84,.81,.75])
    if pattern=="graytan": mcolor=np.array([.64,.45,.27])
    for side in [-1,1]:
        paint(ellipse(cx+side*3,muzzle_y+2,5.3,4.3,1.5),mcolor,True)
    nose=polygon([(cx-3.2,muzzle_y-1.5),(cx+3.2,muzzle_y-1.5),(cx,muzzle_y+1.9)],.6)
    if kind in ("largeears","droopy","compact"):
        nose=ellipse(cx,muzzle_y-1,3.4,2.4,.6)
    paint(nose,[.08,.065,.06])
    mouth=ellipse(cx,muzzle_y+3.5,3.1,.7,.4)
    paint(mouth,[.22,.16,.13])
    # A few faint, fixed whisker strokes.
    if kind in ("round","narrow"):
        for side in [-1,1]:
            for slope in [-.14,.02,.17]:
                line=np.exp(-((Y-(muzzle_y+2+slope*(X-cx))) / .28)**2)
                extent=((side*(X-cx)>5)&(side*(X-cx)<19)).astype(float)
                paint(line*extent*.28,[.82,.81,.76])
    img=np.clip(img,0,1)
    return ((img-.5)/.25).astype(np.float32)
conditions=[]
for kind in ["round","narrow"]:
    for pattern in ["point","blaze","white","gray"]:
        for fur in [0,1]: conditions.append((kind,pattern,fur))
for kind,pattern in [
    ("largeears","tan"),("largeears","blackwhite"),
    ("droopy","blackwhite"),("droopy","tan"),
    ("compact","orange"),("compact","graytan"),
    ("compact","blackwhite"),("compact","tan")]:
    for fur in [0,1]: conditions.append((kind,pattern,fur))
images=[]; metadata=[]
for idx,cond in enumerate(conditions):
    for rep in range(4):
        images.append(render(*cond,seed=400+rep))
        metadata.append((idx,*cond,rep))
images=np.asarray(images).reshape(-1,12288)
for b in range(8): np.save(f"/work/portraits_{b}.npy",images[16*b:16*(b+1)])
np.savez("/work/portrait_design.npz",images=images,conditions=np.array(conditions,dtype=str))
open("/work/portrait_metadata.txt","w").write("\n".join(map(str,metadata)))
print("Fixed conditions:",list(enumerate(conditions)))
print("Created",len(images),"diagnostic inputs.")
