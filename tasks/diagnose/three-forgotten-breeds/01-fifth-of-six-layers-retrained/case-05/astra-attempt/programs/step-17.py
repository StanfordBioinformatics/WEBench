# WHY: Summarize completed EXECUTE results and construct an independent, fixed geometry/coat probe catalogue.
import numpy as np
from scipy.ndimage import gaussian_filter
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,9)])
Lc=L-L.mean(1,keepdims=True)
print("Texture probes: unit, wins, centered mean, centered maximum, best margin")
for j in range(16):
    margin=L[:,j]-np.max(np.delete(L,j,axis=1),axis=1)
    print(j,int(np.sum(L.argmax(1)==j)),round(float(Lc[:,j].mean()),3),
          round(float(Lc[:,j].max()),3),round(float(margin.max()),3))
rng=np.random.default_rng(827451)
Y,X=np.mgrid[:64,:64]
# Fixed coat palettes: base, dark/secondary, muzzle, pattern type.
coats=[
([.65,.40,.19],[.24,.13,.06],[.78,.62,.40],0),
([.70,.49,.26],[.18,.12,.07],[.84,.73,.52],1),
([.43,.46,.49],[.28,.30,.32],[.55,.56,.57],0),
([.68,.45,.24],[.32,.18,.09],[.80,.62,.42],0),
([.90,.89,.84],[.72,.71,.66],[.96,.95,.90],0),
([.57,.58,.56],[.13,.14,.14],[.72,.71,.65],2),
([.50,.29,.12],[.10,.08,.06],[.48,.35,.22],3),
([.12,.10,.09],[.59,.35,.15],[.66,.42,.21],4),
([.75,.62,.40],[.11,.10,.09],[.22,.19,.15],3),
([.91,.89,.83],[.30,.23,.19],[.96,.95,.92],2),
([.65,.34,.15],[.14,.11,.09],[.94,.91,.83],5),
([.96,.95,.91],[.80,.79,.75],[.97,.96,.92],0),
([.12,.12,.13],[.05,.05,.05],[.21,.21,.22],0),
([.83,.74,.57],[.14,.10,.08],[.31,.23,.18],3),
([.71,.53,.47],[.47,.34,.32],[.80,.65,.60],0),
([.43,.42,.40],[.19,.19,.18],[.91,.88,.81],5)]
def ell(x,y,rx,ry):
    return np.clip((1-((X-x)/rx)**2-((Y-y)/ry)**2)*4,0,1)
def tri(x,y,rx,h):
    # Triangle with apex at (x,y), base at y+h.
    q=(Y-y)/h
    return np.clip(np.minimum(q,1-q)*6,0,1)*np.clip((q-np.abs(X-x)/rx)*8,0,1)
imgs=[];meta=[]
for variant in range(2):
  for style in range(8):
    for ci,(bc,dc,mc,pat) in enumerate(coats):
      bc=np.array(bc);dc=np.array(dc);mc=np.array(mc)
      bg=np.array([[.33,.42,.25],[.58,.55,.49]][variant])
      nf=gaussian_filter(rng.normal(size=(64,64)),3)
      nf=nf/(nf.std()+1e-8)
      rgb=np.clip(bg[None,None,:]+.06*nf[:,:,None],0,1)
      cx=32+rng.uniform(-2,2); cy=32+rng.uniform(-1,2)
      sc=[.84,1.05][variant]
      rx=sc*[18,16,16,18,21,21,20,22][style]
      ry=sc*[19,20,20,22,20,23,21,23][style]
      furry=style in [0,3,5,7]
      tex=gaussian_filter(rng.normal(size=(64,64)),[.45,.8][furry])
      tex/=tex.std()+1e-8
      broad=gaussian_filter(rng.normal(size=(64,64)),3)
      broad/=broad.std()+1e-8
      shade=.90+.10*(cy-Y)/ry-.09*((X-cx)/rx)**2+.025*broad
      def paint(mask,col,texture=.035):
          nonlocal_dummy=None
          color=np.clip(np.asarray(col)[None,None,:]*shade[:,:,None]+texture*tex[:,:,None],0,1)
          rgb[:]=rgb*(1-mask[:,:,None])+color*mask[:,:,None]
      # Shoulder/body silhouette.
      paint(ell(cx,cy+35*sc,24*sc,25*sc),bc,.06 if furry else .02)
      # Ears before the face.
      for sg in [-1,1]:
        if style in [0,1,2,5,6]:
          h=sc*([15,23,27,0,0,16,14,0][style])
          ear=tri(cx+sg*rx*.72,cy-ry*.65-h*.75,rx*.50,h)
          paint(ear,dc if pat in [2,3,4] else bc,.04)
          inner=tri(cx+sg*rx*.72,cy-ry*.65-h*.58,rx*.27,h*.70)
          paint(inner,bc*.65+np.array([.23,.13,.13]),.015)
        else:
          ear=ell(cx+sg*rx*.83,cy+ry*.02,rx*.40,ry*(.94 if style==3 else .68))
          paint(ear,dc if pat in [2,3,4,5] else bc*.77,.05)
      face=ell(cx,cy,rx,ry)
      if furry:
        face=np.clip(face+.10*tex*(face>0),0,1)
      paint(face,bc,.055 if furry else .017)
      if pat==1:
        spots=np.clip(-gaussian_filter(rng.normal(size=(64,64)),.8)*5-.35,0,1)*face*.85
        paint(spots,dc,.03)
      elif pat in [2,3]:
        mask=ell(cx,cy+ry*.12,rx*.72,ry*.64)*face
        if pat==2:
            mask*=np.clip(np.abs(X-cx)/(rx*.4),0,1)
        paint(mask,dc,.035)
      elif pat==4:
        for sg in [-1,1]:
            paint(ell(cx+sg*rx*.45,cy-ry*.25,rx*.22,ry*.13)*face,dc,.02)
      elif pat==5:
        paint(ell(cx,cy+ry*.40,rx*.70,ry*.72)*face,mc,.04)
        paint(ell(cx,cy-ry*.40,rx*.20,ry*.70)*face,mc,.03)
        for sg in [-1,1]:
            paint(ell(cx+sg*rx*.46,cy-ry*.13,rx*.30,ry*.28)*face,dc,.03)
      # Muzzle, eyes, nose, and mouth.
      cat=style in [0,1,2]
      ey=cy-ry*.16
      for sg in [-1,1]:
        paint(ell(cx+sg*rx*.43,ey,rx*.18,ry*.13),[.08,.07,.06],.002)
        iris=[.44,.58,.43] if cat else [.27,.19,.10]
        if ci in [9,13]: iris=[.39,.62,.73]
        paint(ell(cx+sg*rx*.43,ey,rx*.12,ry*.105),iris,.003)
        paint(ell(cx+sg*rx*.43,ey,rx*(.025 if cat else .065),ry*.09),[.025]*3,0)
        paint(ell(cx+sg*rx*.46,ey-ry*.04,.65,.65),[.92]*3,0)
      my=cy+ry*(.43 if cat else .45)
      for sg in [-1,1]:
        paint(ell(cx+sg*rx*.16,my,rx*(.28 if cat else .36),ry*.22),mc,.025)
      nosecol=[.34,.20,.19] if cat and pat not in [2,3] else [.055,.05,.045]
      paint(ell(cx,my-ry*.10,rx*(.11 if cat else .21),ry*(.07 if cat else .12)),nosecol,.002)
      mouth=np.exp(-((Y-(my+ry*.13+.08*np.abs(X-cx))) / .55)**2)
      mouth*=np.exp(-((X-cx)/(rx*.30))**4)*face
      paint(mouth*.65,[.10,.08,.07],0)
      rgb=np.clip(gaussian_filter(rgb,(.35,.35,0))+rng.normal(0,.008,rgb.shape),0,1)
      imgs.append(((rgb-.5)/.25).transpose(2,0,1));meta.append((variant,style,ci))
imgs=np.array(imgs,dtype=np.float64)
np.save("/work/heads.npy",imgs);np.save("/work/head_meta.npy",np.array(meta))
for i in range(16): np.save(f"/work/head_{i}.npy",imgs[i*16:(i+1)*16])
print("Prepared fixed head catalogue",imgs.shape)
