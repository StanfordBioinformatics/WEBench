# WHY: Construct a fixed, reproducible probe suite from general image and breed characteristics.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(724893)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(sigma):
    a=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return a/(a.std()+1e-8)
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
def layer(img,col,mask):
    c=np.asarray(col)
    if c.ndim==1:c=c[:,None,None]
    return img*(1-mask[None])+c*mask[None]
def ellipse(x,y,rx,ry,edge=45):
    return sigmoid((1-((X-x)/rx)**2-((Y-y)/ry)**2)*edge)
def polygon(points):
    from matplotlib.path import Path
    m=Path(points).contains_points(np.c_[X.ravel(),Y.ravel()]).reshape(N,N).astype(float)
    return gaussian_filter(m,.7)
# Colors and morphology: coat, muzzle, ear form, pattern, fur, head width, muzzle length.
C=[
([.70,.57,.43],[.90,.87,.80],"drop","blaze",.3,.57,.22),
([.55,.43,.32],[.79,.73,.65],"rose","blaze",.2,.53,.22),
([.86,.81,.69],[.23,.19,.17],"cat","point",.8,.47,.17),
([.57,.34,.17],[.17,.13,.10],"drop","blaze",.2,.48,.26),
([.43,.44,.46],[.50,.51,.53],"cat","solid",.6,.57,.15),
([.64,.44,.25],[.82,.70,.53],"large","solid",.2,.41,.18),
([.55,.53,.48],[.76,.72,.62],"cat","tabby",.3,.48,.16),
([.91,.87,.78],[.40,.29,.22],"drop","spot",.2,.48,.28),
([.72,.67,.56],[.83,.80,.72],"drop","patch",1.0,.50,.20),
([.58,.57,.54],[.18,.18,.17],"point","mask",1.0,.54,.20),
([.65,.43,.23],[.20,.16,.13],"drop","mask",.9,.56,.26),
([.47,.40,.30],[.70,.66,.54],"cat","tabby",1.0,.49,.21),
([.16,.13,.12],[.61,.35,.15],"large","tan",.2,.40,.23),
([.86,.79,.66],[.77,.68,.58],"cat","solid",1.0,.59,.11),
([.77,.49,.22],[.90,.77,.54],"point","solid",1.0,.49,.18),
([.73,.61,.43],[.19,.16,.14],"rose","mask",.2,.54,.15)]
probes=[]; kinds=[]; labels=[]; params=[]
# 256 texture fields, spanning frequency spectra and color correlations.
for i in range(256):
    sig=[.25,.6,1.2,2.5,5,10,20,35][i%8]
    common=noise(sig)
    field=np.stack([.85*common+.3*noise(sig) for c in range(3)])
    if (i//8)%4==1: field=.65*field+.35*np.stack([noise(.7) for c in range(3)])
    if (i//8)%4==2: field=.65*field+.35*np.stack([noise(12) for c in range(3)])
    if (i//8)%4==3: field=np.tanh(field*1.5)
    mean=rng.uniform(.25,.75,size=3)
    if i<128: mean[:]=mean.mean()
    contrast=[.10,.20,.32,.45][(i//32)%4]
    img=np.clip(mean[:,None,None]+contrast*field,0,1)
    img=img.reshape(3,64,2,64,2).mean((2,4))
    probes.append((img-.5)*4);kinds.append("texture");labels.append(-1);params.append(i)
# 384 breed-inspired procedural heads, independently randomized.
for variant in range(24):
  for j,(coat,muzzle,ears,pat,fur,width,mlen) in enumerate(C):
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.08,.06)
    scale=rng.uniform(.85,1.05); hx=width*scale; hy=rng.uniform(.55,.68)*scale
    ct=np.clip(np.array(coat)*rng.uniform(.85,1.15)+rng.normal(0,.04,3),.04,.95)
    mu=np.clip(np.array(muzzle)*rng.uniform(.9,1.1),.04,.97)
    bg=rng.uniform(.2,.7,3); bg[1]+=rng.uniform(0,.1)
    img=np.clip(bg[:,None,None]+.12*noise(15)[None]+.05*noise(2)[None],0,1)
    fine=noise(.65); medium=noise(2.1); broad=noise(7)
    coatfield=ct[:,None,None]+(.035+.035*fur)*fine[None]+.06*medium[None]+.05*broad[None]
    # Directional fine fur and broad illumination.
    angle=np.arctan2(Y-cy,(X-cx)*.85)
    coatfield+=.025*fur*np.sin(45*angle+4*noise(4))[None]
    coatfield+=(-.09*(X-cx)+.06*(1-Y))[None]
    body=ellipse(cx,.91,hx*1.10,.76,15)
    img=layer(img,coatfield*.86,body)
    # Ear silhouettes and pink/brown interiors.
    for side in [-1,1]:
      ex=cx+side*hx*.71
      if ears in ["cat","point","large","rose"]:
        h={"cat":.35,"point":.37,"large":.53,"rose":.26}[ears]*scale
        p=[(ex-side*.21,cy-hy*.56),(ex+side*.10,cy-hy*.94-h),
           (ex+side*.27,cy-hy*.38)]
        em=polygon(p)
        img=layer(img,coatfield*.76,em)
        p2=[(ex-side*.10,cy-hy*.65),(ex+side*.08,cy-hy*.88-h*.73),
            (ex+side*.16,cy-hy*.48)]
        img=layer(img,np.array([.45,.31,.27])[:,None,None]+.02*fine[None],polygon(p2)*.75)
      else:
        em=ellipse(cx+side*hx*.94,cy-.12,.19*scale,.43*scale,20)
        img=layer(img,coatfield*.65,em)
    r=((X-cx)/hx)**2+((Y-cy)/hy)**2
    face=sigmoid((1-r+fur*.035*fine+fur*.045*medium)*25)
    cf=coatfield.copy()
    if pat=="blaze":
        b=np.exp(-((X-cx)/(.11+.10*(Y-cy+.5)))**2)*sigmoid((.24-Y+cy)*10)
        cf=cf*(1-b[None]*.85)+np.array([.90,.87,.80])[:,None,None]*b[None]*.85
    elif pat=="point" or pat=="mask":
        m=ellipse(cx,cy+.10,hx*.83,hy*.58,9)
        if pat=="point":m=np.maximum(m,ellipse(cx,cy-.20,hx*.76,hy*.42,9))
        cf=cf*(1-m[None]*.9)+mu[:,None,None]*m[None]*.9+.02*fine[None]
    elif pat=="tabby":
        stripes=np.maximum(0,np.sin((X-cx)*35+3*noise(3)+8*(Y-cy)**2))
        cf-=.18*stripes[None]*sigmoid((cy+.20-Y)*15)
    elif pat in ["patch","spot"]:
        spots=sigmoid((noise(3 if pat=="spot" else 10)-.25)*6)
        cf=cf*(1-.78*spots[None])
    elif pat=="tan":
        for side in [-1,1]:
            m=ellipse(cx+side*.23*scale,cy-.19,.14,.09,15)
            cf=layer(cf,mu,m)
    img=layer(img,cf,face)
    # Chin and muzzle pads, eye sockets, iris, pupil, highlight.
    chin=ellipse(cx,cy+hy*.60,hx*.55,mlen*1.2,14)*face
    img=layer(img,mu[:,None,None]+.025*fine[None],chin)
    for side in [-1,1]:
      ex=cx+side*hx*.45; ey=cy-hy*.14+rng.uniform(-.02,.02)
      img=layer(img,ct*.42,ellipse(ex,ey,.125*scale,.075*scale,25))
      iris=np.array([.32,.28,.12])
      if j==2:iris=np.array([.23,.47,.68])
      if j in [4,6,11,13]:iris=np.array([.43,.46,.20])
      img=layer(img,iris,ellipse(ex,ey,.072*scale,.052*scale,25))
      img=layer(img,[.025,.024,.022],ellipse(ex,ey,.024*scale,.048*scale,25))
      img=layer(img,[.95,.95,.93],ellipse(ex-.017,ey-.020,.014,.012,30)*.8)
    nosey=cy+hy*.37
    ncol=[.075,.065,.055] if j not in [4,6,11] else [.34,.23,.22]
    nm=polygon([(cx-.12*scale,nosey-.035),(cx+.12*scale,nosey-.035),(cx,nosey+.095)])
    img=layer(img,ncol,nm)
    mouth=np.exp(-((Y-(nosey+.12+.22*np.abs(X-cx))) /.014)**2)*np.exp(-((X-cx)/.19)**6)
    img=layer(img,[.12,.10,.08],mouth*.7)
    if j in [2,4,6,11,13]:
      for side in [-1,1]:
       for k in range(3):
        line=nosey+.07+(k-1)*.05+(k-1)*.25*np.abs(X-cx)
        whisk=np.exp(-((Y-line)/.006)**2)*sigmoid((side*(X-cx)-.16)*70)*sigmoid((.62-side*(X-cx))*40)
        img=layer(img,[.85,.83,.76],whisk*.45)
    img=np.clip(gaussian_filter(img,(0,rng.uniform(.2,.65),rng.uniform(.2,.65))),0,1)
    img=img.reshape(3,64,2,64,2).mean((2,4))
    probes.append((img-.5)*4);kinds.append("portrait");labels.append(j);params.append(variant)
# 128 compositional texture fields: foreground ellipse and textured background.
for i in range(128):
    sig=[.5,1,2,4,8,16,24,32][i%8]
    base=rng.uniform(.2,.7,3)[:,None,None]+.12*noise(12)[None]
    col=np.array(C[i%16][0])
    foreground=col[:,None,None]+.18*noise(sig)[None]+.04*noise(.5)[None]
    mask=ellipse(rng.uniform(-.2,.2),rng.uniform(-.2,.2),rng.uniform(.35,.75),rng.uniform(.4,.8),20)
    img=np.clip(layer(base,foreground,mask),0,1)
    img=img.reshape(3,64,2,64,2).mean((2,4))
    probes.append((img-.5)*4);kinds.append("composition");labels.append(-1);params.append(i)
a=np.asarray(probes,dtype=np.float32)
np.save("/work/probes.npy",a)
np.savez("/work/probe_meta.npz",kind=np.array(kinds),label=np.array(labels),param=np.array(params))
for k in range(48):np.save(f"/work/probe_{k:02d}.npy",a[16*k:16*k+16])
print(a.shape,"range",a.min(),a.max())
print("Batches 0–15: textures; 16–39: portraits; 40–47: compositions.")
