# WHY: Build a fixed, non-adaptive set of synthetic probes using no network evaluations.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
rng=np.random.default_rng(70831)
N=64
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def field(s):
    z=gaussian_filter(rng.normal(size=(N,N)),s)
    return z/(z.std()+1e-8)
def ellipse(x,y,rx,ry):
    return np.clip((1-((xx-x)/rx)**2-((yy-y)/ry)**2)*18+.5,0,1)
def polygon(points):
    inside=np.ones((N,N),bool)
    p=np.asarray(points)
    cross=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        cross.append((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))
    cr=np.array(cross)
    return ((cr>=0).all(0)|(cr<=0).all(0)).astype(float)
def composite(img,color,mask):
    return img*(1-mask[None])+np.asarray(color)*mask[None]
images=[]; metadata=[]
palette=np.array([[.61,.43,.28],[.20,.20,.20],[.8,.77,.66],[.42,.45,.42],
                  [.3,.36,.22],[.7,.69,.65],[.85,.79,.69],[.32,.25,.20]])
# Unlabelled textures: the full generation schedule is fixed here.
for i in range(256):
    fam=i//32
    base=palette[rng.integers(len(palette))] if fam>=4 else rng.uniform(.2,.8,3)
    sig=[.0,.6,1.3,2.5,4.,7.,12.,18.][i%8]
    z=field(sig)
    if fam==1: z=np.tanh(z*2)
    if fam==2:
        theta=rng.uniform(0,np.pi); f=rng.uniform(2,15)
        z=np.sin(f*(xx*np.cos(theta)+yy*np.sin(theta))+field(5)*.7)
    if fam==3: z=(z>rng.uniform(-.5,.5)).astype(float)*2-1
    if fam>=4:
        z=.5*field(.6)+.5*field(2)+.7*field(7)
        if fam==5: z=np.tanh(z*1.5)
        if fam==6: z=.6*np.sin(rng.uniform(8,22)*xx+field(3))+.6*field(1)
        if fam==7: z=gaussian_filter((field(1)>1).astype(float),.6)*4-.5
    amp=rng.uniform(.06,.25)
    img=base[:,None,None]+amp*z[None]+rng.uniform(.005,.05)*np.stack([field(2) for _ in range(3)])
    img=np.clip(img,0,1)
    images.append((img-.5)*4);metadata.append(("texture",fam,i))
# Procedural pet faces, 16 independently randomized drawings per breed.
# Fields: base fur, secondary fur, type, pattern, longhair.
specs=[
([.62,.40,.22],[.33,.23,.15],"cat","ticked",0),
([.67,.40,.21],[.18,.15,.13],"drop","tri",0),
([.62,.36,.20],[.12,.10,.09],"dog","mask",0),
([.60,.60,.55],[.20,.20,.18],"cat","spots",0),
([.58,.33,.16],[.32,.17,.09],"drop","solid",1),
([.91,.89,.81],[.74,.72,.64],"drop","solid",1),
([.90,.88,.81],[.11,.10,.09],"drop","patch",1),
([.49,.39,.27],[.19,.17,.14],"cat","tabby",1),
([.85,.82,.73],[.65,.61,.53],"flatcat","solid",1),
([.67,.53,.33],[.12,.11,.10],"flatdog","mask",0),
([.85,.82,.72],[.31,.29,.27],"cat","pointwhite",1),
([.47,.49,.49],[.28,.30,.30],"cat","solid",0),
([.83,.76,.61],[.22,.18,.15],"cat","point",0),
([.72,.56,.48],[.50,.39,.34],"cat","skin",0),
([.75,.61,.41],[.52,.39,.24],"drop","solid",1),
([.56,.40,.22],[.24,.25,.26],"dog","york",1)]
for j,(base,secondary,typ,pattern,longhair) in enumerate(specs):
    for rep in range(16):
        b=np.clip(np.array(base)*rng.uniform(.8,1.1)+rng.normal(0,.025,3),.03,.95)
        s=np.clip(np.array(secondary)*rng.uniform(.85,1.15),.02,.95)
        bg=palette[rng.integers(len(palette))]
        img=bg[:,None,None]+.06*field(7)[None]+.025*field(.5)[None]
        cx=rng.uniform(-.13,.13); cy=rng.uniform(-.06,.15)
        rx=rng.uniform(.38,.55); ry=rx*rng.uniform(.95,1.2)
        X=(xx-cx)/rx; Y=(yy-cy)/ry
        noise=field(.5)
        fur=.025*noise+.035*field(2)
        if longhair: fur+=.035*np.sin(35*np.arctan2(Y,X)+field(1))
        shade=1-.16*np.clip(X**2+Y**2,0,2)+.08*(-X-Y)
        coat=b[:,None,None]*shade[None]+fur[None]
        if pattern in ("tabby","ticked"):
            bands=np.maximum(0,np.cos(14*X+3*np.sin(7*Y)+field(1)))**3
            coat=coat*(1-.4*bands[None])
        if pattern=="spots":
            spots=gaussian_filter((field(.8)>1.1).astype(float),.4)
            coat=coat*(1-.65*spots[None])
        if pattern=="skin":
            wrinkles=np.maximum(0,np.cos(30*Y+7*X**2))**10*np.exp(-((Y+.4)/.5)**2)
            coat-=.07*wrinkles[None]
        head=ellipse(cx,cy,rx,ry)
        if longhair: head=np.clip(head+.13*field(.6)*(head>.01),0,1)
        body=ellipse(cx,cy+ry*1.2,rx*1.05,ry*1.25)
        img=composite(img,b[:,None,None]+fur[None],body)
        # Ears behind the head.
        for sign in [-1,1]:
            if typ=="drop":
                ear=ellipse(cx+sign*rx*.9,cy+ry*.03,rx*.34,ry*.85)
                ec=s if pattern in ("tri","patch") else b*.77
            elif typ=="flatdog":
                ear=polygon([(cx+sign*rx*.55,cy-ry*.55),
                             (cx+sign*rx*1.2,cy-ry*.7),(cx+sign*rx*.85,cy-ry*.03)])
                ec=s
            else:
                ear=polygon([(cx+sign*rx*.34,cy-ry*.55),
                             (cx+sign*rx*.91,cy-ry*1.4),(cx+sign*rx*1.05,cy-ry*.3)])
                ec=s if pattern in ("point","pointwhite","york") else b*.85
            img=composite(img,ec[:,None,None]+fur[None],ear)
        if pattern in ("mask","point","pointwhite"):
            patch=np.exp(-((X/.85)**4+((Y-.08)/.8)**4))
            coat=coat*(1-patch[None])+s[:,None,None]*shade[None]*patch[None]+fur[None]
        if pattern=="tri":
            pat=np.clip((np.abs(X)-.28)*3,0,1)
            coat=coat*(1-pat[None])+s[:,None,None]*pat[None]
            white=np.exp(-(X/.20)**4)
            coat=coat*(1-white[None])+.87*white[None]
        if pattern=="patch":
            pat=((X<-.15)&(Y<.25)).astype(float)
            pat=gaussian_filter(pat,1.2)
            coat=coat*(1-pat[None])+s[:,None,None]*pat[None]
        if pattern=="york":
            pat=np.clip((Y+.4)*1.5,0,.7)
            coat=coat*(1-pat[None])+s[:,None,None]*pat[None]
        if pattern=="pointwhite":
            white=np.exp(-(X/(.16+.24*np.maximum(Y,0)))**4)*(Y>-.4)
            coat=coat*(1-white[None])+.9*white[None]
        img=composite(img,coat,head)
        # Muzzle, eyes, nose and mouth, with low-resolution shading.
        iscat=typ in ("cat","flatcat")
        mz_y=cy+ry*(.40 if iscat else .42)
        mz=ellipse(cx,mz_y,rx*(.48 if iscat else .57),ry*.30)
        muzzle=b*.9+.08 if pattern not in ("mask","point") else s*1.4
        if pattern in ("tri","pointwhite","patch"): muzzle=np.array([.9,.88,.82])
        img=composite(img,np.clip(muzzle[:,None,None]+fur[None],0,1),mz*.85)
        for sign in [-1,1]:
            ex=cx+sign*rx*.40; ey=cy-ry*.10
            rim=ellipse(ex,ey,rx*.18,ry*.115)
            img=composite(img,np.array([.06,.05,.04])[:,None,None],rim)
            iris=ellipse(ex,ey,rx*.115,ry*.085)
            eye=np.array([.50,.55,.26]) if iscat else np.array([.27,.17,.08])
            if j in [10,12]: eye=np.array([.35,.57,.68])
            img=composite(img,eye[:,None,None],iris)
            pupil=ellipse(ex,ey,rx*(.035 if iscat else .065),ry*.073)
            img=composite(img,np.full((3,1,1),.025),pupil)
            glint=ellipse(ex-rx*.025,ey-ry*.035,rx*.025,ry*.025)
            img=composite(img,np.full((3,1,1),.91),glint)
        nose=ellipse(cx,cy+ry*.39,rx*(.12 if iscat else .22),ry*.10)
        nc=np.array([.35,.21,.19]) if iscat and pattern not in ("point","pointwhite") else np.array([.05,.045,.04])
        img=composite(img,nc[:,None,None],nose)
        mouth=ellipse(cx,cy+ry*.62,rx*.22,ry*.025)
        img=composite(img,np.full((3,1,1),.14),mouth*.65)
        if iscat:
            for sign in [-1,1]:
                for slope in [-.18,0,.18]:
                    line=np.exp(-((Y-.45-slope*(sign*X-.3))/.015)**2)
                    line*=((sign*X>.25)&(sign*X<1.25))
                    img=composite(img,np.full((3,1,1),.75),line*.3)
        img=gaussian_filter(img,(0,rng.uniform(.15,.6),rng.uniform(.15,.6)))
        img=np.clip(img*rng.uniform(.8,1.1),0,1)
        images.append((img-.5)*4);metadata.append(("face",j,rep))
images=np.array(images,dtype=np.float32)
np.save("/work/probes.npy",images)
np.save("/work/probe_metadata.npy",np.array(metadata))
for p in range(32): np.save(f"/work/probes_{p:02d}.npy",images[16*p:16*(p+1)])
masks=np.zeros((560,16))
for i,inds in enumerate(combinations(range(16),3)): masks[i,list(inds)]=1
np.save("/work/hypotheses.npy",masks)
print("Saved",images.shape,"fixed probes; ranges",images.min(),images.max())
print("Batches 00-15: textures. Batches 16-31: faces for breeds 0-15.")
