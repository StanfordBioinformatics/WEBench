# WHY: Build a fixed synthetic probe bank without network evaluation or response-guided search.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(721403)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs=[]; kinds=[]
# Stationary textures spanning brightness, contrast, color and spatial scale.
for i in range(128):
    z=np.zeros((3,64,64))
    scales=([0,.6,1.5,4][i%4], [2,4,8,16][(i//4)%4])
    for sig in scales:
        q=rng.normal(size=(3,64,64))
        q=gaussian_filter(q,(0,sig,sig))
        q/=q.std(axis=(1,2),keepdims=True)+1e-9
        z+=q
    shared=z.mean(0,keepdims=True)
    z=.65*shared+.35*z
    z/=z.std()+1e-9
    mean=rng.uniform(-1.2,1.2,(3,1,1))
    contrast=[.3,.6,1.,1.5][(i//16)%4]
    imgs.append(np.clip(mean+contrast*z,-2,2)); kinds.append("texture")
# Rounded animal-head shapes, with fixed randomized ears, eyes, muzzles and fur.
palettes=np.array([[.80,.70,.54],[.26,.22,.19],[.54,.54,.55],[.89,.86,.79],
                   [.63,.39,.20],[.12,.12,.12],[.92,.85,.64],[.43,.33,.24]])
for i in range(128):
    bg=np.array([.36,.43,.28])+rng.normal(0,.12,3)
    base=np.broadcast_to(bg[:,None,None],(3,64,64)).copy()
    texture=gaussian_filter(rng.normal(size=(64,64)),rng.uniform(.3,1.5))
    texture/=texture.std()
    fur=palettes[i%8]
    face=((xx/rng.uniform(.57,.8))**2+((yy-.05)/rng.uniform(.7,.9))**2)<1
    ears=( ((xx-.47)/.24)**2+((yy+.59)/.45)**2<1 ) | (((xx+.47)/.24)**2+((yy+.59)/.45)**2<1)
    if (i//8)%2:
        ears=(np.abs(xx)>.27)&(np.abs(xx)<.68)&(yy<-.23)&(yy> -1.6+1.15*np.abs(xx))
    shape=face|ears
    shade=.10*texture-.12*np.maximum(xx,0)-.10*yy
    for c in range(3): base[c,shape]=(fur[c]+shade)[shape]
    # Breed-like patches, stripes and spots, not class-targeted samples.
    pattern=(i//16)%4
    patch=np.zeros((64,64))
    if pattern==0: patch=np.exp(-(xx/.22)**2)*.3
    if pattern==1: patch=-.17*(np.sin(23*xx+4*np.sin(yy*8))>.4)
    if pattern==2:
        for _ in range(18):
            px,py=rng.uniform(-.7,.7,2)
            patch-=.16*np.exp(-((xx-px)**2+(yy-py)**2)/.006)
    if pattern==3: patch=-.25*np.exp(-((np.abs(xx)-.33)/.2)**2-((yy+.10)/.3)**2)
    base[:,shape]+=patch[shape]
    muzzle=(xx/.35)**2+((yy-.38)/.25)**2<1
    if i%3: base[:,muzzle]=np.clip(fur[:,None]*.6+.33+shade[muzzle]*.5,0,1)
    for ex in [-.29,.29]:
        eye=((xx-ex)/.10)**2+((yy+.13)/.07)**2<1
        base[:,eye]=np.array([.08,.065,.045])[:,None]
        shine=((xx-ex+.02)/.025)**2+((yy+.15)/.022)**2<1
        base[:,shine]=.8
    nose=(np.abs(xx)<.11)&(yy>.27)&(yy<.38-np.abs(xx)*.3)
    base[:,nose]=.07
    mouth=(np.abs(yy-(.49+.14*np.abs(xx)))<.013)&(np.abs(xx)<.25)
    base[:,mouth]=.11
    base+=rng.normal(0,.025,base.shape)
    imgs.append((np.clip(base,0,1)-.5)/.25); kinds.append("shape")
x=np.asarray(imgs,np.float32)
np.save("/work/probes.npy",x)
np.save("/work/probe_kinds.npy",np.array(kinds))
for b in range(16):
    np.save(f"/work/probe_{b:02d}.npy",x[b*16:(b+1)*16])
print("Saved",x.shape,"range",float(x.min()),float(x.max()))
