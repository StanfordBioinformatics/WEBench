# WHY: Build a fixed, non-adaptive diagnostic image panel using only procedural drawing and general breed appearance knowledge.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from pathlib import Path
rng=np.random.default_rng(90217)
Y,X=np.mgrid[0:64,0:64].astype(float)

def noise(s):
    a=gaussian_filter(rng.normal(size=(64,64)),s)
    return a/(a.std()+1e-9)
def ell(cx,cy,rx,ry):
    return ((X-cx)/rx)**2+((Y-cy)/ry)**2
def poly(points):
    pp=np.array(points)
    out=np.ones((64,64),bool)
    cross=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        cross.append((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))
    c=np.array(cross)
    return (np.all(c>=0,axis=0)|np.all(c<=0,axis=0)).astype(float)
def blend(im,color,mask,blur=.4):
    if blur: mask=gaussian_filter(mask.astype(float),blur)
    mask=np.clip(mask,0,1)[...,None]
    return im*(1-mask)+np.asarray(color)*mask
pal=np.array([
    [.43,.40,.36],[.55,.31,.13],[.68,.49,.27],[.43,.45,.47],
    [.68,.46,.26],[.62,.63,.58],[.30,.19,.13],[.87,.85,.76],
    [.55,.37,.20],[.77,.49,.22],[.62,.32,.16],[.87,.87,.82],
    [.73,.40,.18],[.79,.73,.61],[.68,.53,.46],[.64,.43,.21]
])
def make(j,v):
    cat=j in [2,3,5,13,14]
    # Background and lighting vary independently of the diagnostic outcome.
    bgpal=np.array([[.25,.33,.16],[.40,.36,.29],[.55,.53,.45],[.26,.31,.35],
                    [.65,.64,.59],[.22,.20,.17]])
    bg=bgpal[rng.integers(len(bgpal))]
    field=.08*noise(7)+.035*noise(2)+.014*noise(.5)
    im=bg[None,None,:]+field[...,None]
    im+=.035*noise(9)[...,None]*rng.normal(size=(1,1,3))
    close=v%3!=0
    cx=32+rng.uniform(-4,4)
    cy=(31 if close else 24)+rng.uniform(-3,3)
    rx=(17 if close else 12)*rng.uniform(.88,1.12)
    ry=rx*(.94 if cat else 1.13)*rng.uniform(.9,1.1)
    if j in [0,3,7,8,9,10,11]: rx*=1.12
    if j==14: rx*=.88
    base=np.clip(pal[j]*rng.uniform(.83,1.13)+rng.normal(0,.035,3),.05,.94)
    if j==0 and v%4==0: base=np.array([.67,.50,.36])
    if j in [7,11] and v%5==0: base=np.array([.75,.75,.70])
    fine=noise(.45); med=noise(1.7); slow=noise(6)
    long=j in [7,8,9,11,15]
    fur=gaussian_filter(rng.normal(size=(64,64)),(.8 if long else .35,.25))
    fur/=fur.std()
    tex=.024*fine+.018*med+(.04 if long else .015)*fur
    if j==14: tex=.009*fine+.013*med
    # Coat markings, fixed by breed description.
    marking=np.zeros((64,64))
    if j in [2,5,6]:
        for _ in range(55 if j==6 else 35):
            sx,sy=rng.uniform(0,64,2)
            sz=rng.uniform(.6,1.7)
            d=((X-sx)/sz)**2+((Y-sy)/(sz*rng.uniform(.7,1.6)))**2
            marking+=np.exp(-d*.9) if j!=2 else np.exp(-((np.sqrt(d)-.8)/.32)**2)
        marking=np.clip(marking,0,1)*(.29 if j!=6 else .24)
    coat=base[None,None,:]+(tex+.03*slow-marking)[...,None]
    if j==15:
        coat-=.25*np.clip((Y-cy)/18,0,1)[...,None]
    # Body and chest.
    body=ell(cx+rng.uniform(-3,3),cy+ry*1.8,rx*1.16,ry*1.5)
    bm=np.clip((1-body)*5+.18*med,0,1)
    im=blend(im,coat*.88,bm,.5)
    if j in [0,1,4,6,7,9,10,11,12,13]:
        cm=np.clip((1-ell(cx,cy+ry*1.65,rx*.66,ry*1.4))*5,0,1)*bm
        chest=np.array([.86,.83,.75])+(tex-.03)[...,None]
        im=blend(im,chest,cm,.7)
    # Ears behind the head.
    erect=cat or j in [4,9,11,12,15]
    for side in [-1,1]:
        ex=cx+side*rx*.78
        if erect:
            large=j in [4,14]
            top=cy-ry*(1.9 if large else 1.48)
            pts=[(ex-side*rx*.43,cy-ry*.58),(ex+side*rx*.36,cy-ry*.55),
                 (ex+side*rx*.22,top)]
            em=poly(pts)
            ecolor=coat*.9
            if j==13: ecolor=coat*.28
            im=blend(im,ecolor,em,.6)
            pts2=[(ex-side*rx*.2,cy-ry*.65),(ex+side*rx*.2,cy-ry*.65),
                  (ex+side*rx*.17,top+ry*.17)]
            inner=np.array([.51,.36,.33])+tex[...,None]
            if j in [9,11,12]: inner=coat*.65
            if j==13: inner=coat*.23
            im=blend(im,inner,poly(pts2),.5)
        else:
            em=np.clip((1-ell(ex+side*rx*.12,cy+ry*.05,rx*.45,ry*.96))*5,0,1)
            ear=coat*(.62 if j in [1,6,8,10] else .85)
            if j==7: ear=coat*.9
            im=blend(im,ear,em,.7)
    # Soft head silhouette with subtle fur irregularity.
    d=ell(cx,cy,rx,ry)
    hm=np.clip((1-d)*6+(.25 if long else .06)*med,0,1)
    shading=.11*np.clip((X-cx)/rx,-1,1)-.06*np.clip((Y-cy)/ry,-1,1)
    shading-=.12*np.clip(d-.3,0,1)
    head=coat+shading[...,None]
    im=blend(im,head,hm,.5)
    # Dark colour points / face masks.
    if j in [8,13]:
        fm=np.clip((1-ell(cx,cy+ry*.19,rx*.72,ry*.73))*3,0,1)*hm
        dark=base*.25+(tex*.7+shading*.35)[...,None]
        im=blend(im,dark,fm,.9)
    if j in [1,10]:
        blaze=np.clip((1-ell(cx,cy+ry*.06,rx*.24,ry*.92))*4,0,1)*hm
        im=blend(im,np.array([.88,.85,.77])+tex[...,None],blaze,.8)
        if j==10:
            for side in [-1,1]:
                mask=np.clip((1-ell(cx+side*rx*.5,cy-ry*.08,rx*.37,ry*.45))*4,0,1)*hm
                im=blend(im,coat*.30,mask,.7)
    # A short muzzle for cats, longer/broader muzzle for dogs.
    my=cy+ry*(.40 if cat else .50)
    mx=rx*(.50 if cat else .57)
    mry=ry*(.32 if cat else .40)
    muzzle=np.clip((1-ell(cx,my,mx,mry))*5,0,1)*hm
    mc=base*.98+np.array([.055,.05,.04])
    if j in [0,1,4,7,9,10,11,12]: mc=np.array([.87,.83,.75])
    if j in [8,13]: mc=base*.25
    if j==14: mc=base*1.05
    im=blend(im,mc+(tex*.7-.025*(Y-my)/mry)[...,None],muzzle,.75)
    # Eyes, irises and highlights.
    for side in [-1,1]:
        ex=cx+side*rx*(.45 if cat else .43)
        ey=cy-ry*(.08 if cat else .13)+rng.uniform(-.35,.35)
        er=rx*(.135 if cat else (.125 if j==4 else .10))
        eye=np.clip((1-ell(ex,ey,er*1.35,er*.9))*5,0,1)
        im=blend(im,np.array([.065,.055,.045]),eye,.28)
        iris=np.array([.45,.51,.23]) if cat else np.array([.24,.16,.08])
        if j==3: iris=np.array([.67,.43,.16])
        if j==13: iris=np.array([.34,.53,.65])
        im=blend(im,iris,np.clip((1-ell(ex,ey,er*.76,er*.72))*5,0,1),.18)
        im=blend(im,np.array([.025,.025,.025]),
                 np.clip((1-ell(ex,ey,er*(.23 if cat else .45),er*.66))*5,0,1),.12)
        im=blend(im,np.array([.9,.9,.85]),
                 np.exp(-((X-ex+.35)**2+(Y-ey+.35)**2)/.22),.15)
    # Nose and mouth.
    ny=my-(.02 if cat else .13)*ry
    nr=rx*(.13 if cat else .19)
    nose=poly([(cx-nr,ny),(cx+nr,ny),(cx,ny+nr*.8)])
    if not cat: nose=np.clip((1-ell(cx,ny,nr,nr*.65))*5,0,1)
    nc=np.array([.10,.08,.065]) if j not in [2,3,5,14] else np.array([.40,.24,.23])
    im=blend(im,nc,nose,.25)
    mouth=np.exp(-((Y-(ny+nr*.95+.075*np.abs(X-cx)))**2)/.23)
    mouth*=np.exp(-((X-cx)/(mx*.7))**6)
    im=blend(im,np.array([.14,.11,.10]),mouth*.55,.2)
    if cat and v%2==0:
        for side in [-1,1]:
            for slope in [-.25,.05,.3]:
                line=np.exp(-((Y-(my+1+slope*(X-cx)))**2)/.12)
                line*=((X-cx)*side>mx*.35)&((X-cx)*side<mx*1.6)
                im=blend(im,np.array([.75,.72,.65]),line*.35,.1)
    if j==14:
        for offset in [-.45,-.62,-.78]:
            line=np.exp(-((Y-(cy+offset*ry+.015*(X-cx)**2))**2)/.7)
            im=blend(im,base*.7,line*.3*hm,.25)
    im=rotate(im,rng.uniform(-12,12),axes=(0,1),reshape=False,mode="nearest",order=1)
    im=gaussian_filter(im,(rng.uniform(.1,.5),rng.uniform(.1,.5),0))
    im=np.clip(im*rng.uniform(.88,1.08)+rng.uniform(-.04,.04),0,1)
    return ((im-.5)/.25).transpose(2,0,1).astype(np.float32)

images=np.stack([make(j,v) for v in range(32) for j in range(16)])
np.save("/work/procedural_panel.npy",images)
np.save("/work/procedural_ids.npy",np.tile(np.arange(16),32))
for b in range(32):
    np.save(f"/work/probe_{b:02d}.npy",images[b*16:(b+1)*16])
print("Saved fixed panel", images.shape, "range",images.min(),images.max())
