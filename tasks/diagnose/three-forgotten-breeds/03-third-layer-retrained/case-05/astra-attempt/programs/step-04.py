# WHY: Build a fixed unlabeled probe gallery spanning noise, smooth textures, and textured organic shapes for EXECUTE only.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(691927)
H=64
yy,xx=np.mgrid[-1:1:complex(H),-1:1:complex(H)]
def field(alpha):
    z=rng.normal(size=(H,H))
    fy=np.fft.fftfreq(H)[:,None]; fx=np.fft.rfftfreq(H)[None,:]
    r=np.sqrt(fy*fy+fx*fx); r[0,0]=1
    z=np.fft.irfft2(np.fft.rfft2(z)*r**(-alpha/2),s=(H,H)).real
    return (z-z.mean())/(z.std()+1e-8)
def colour_texture(alpha):
    a=field(alpha)
    return np.stack([.85*a+.35*field(alpha) for _ in range(3)],axis=0)
images=[]; family=[]
# Families 0..3: independent noise and progressively correlated textures.
for fam,alpha in enumerate([0,1.5,3,4]):
    for k in range(32):
        z=colour_texture(alpha)
        tint=rng.uniform(-.5,.5,size=(3,1,1))
        scale=rng.uniform(.45,1.15)
        images.append(np.clip(z*scale+tint,-2,2)); family.append(fam)
# Families 4..5: random organic regions, without and with short oriented fur-like texture.
for fam in [4,5]:
    for k in range(32):
        base=colour_texture(3)*.2+rng.uniform(-1.3,1.1,size=(3,1,1))
        for patch in range(rng.integers(3,8)):
            cx,cy=rng.uniform(-.9,.9,2); sx,sy=rng.uniform(.1,.7,2)
            m=1/(1+np.exp(np.clip(15*((xx-cx)**2/sx**2+(yy-cy)**2/sy**2-1),-40,40)))
            tint=rng.uniform(-1.6,1.5,size=(3,1,1))
            tex=colour_texture(2.2)*rng.uniform(.1,.45)
            if fam==5:
                zz=gaussian_filter(rng.normal(size=(H,H)),sigma=(.35,rng.uniform(1,3)))
                zz/=zz.std()
                tex+=zz[None]*.2
            base=base*(1-m)+m*(tint+tex)
        images.append(np.clip(base,-2,2)); family.append(fam)
# Families 6..9: unlabeled textured, bilaterally structured organic shapes,
# varying their shape, palette and feature scale continuously rather than assigning breeds.
for fam in range(6,10):
    for k in range(32):
        back=colour_texture(3.5)*.25+rng.uniform(-1,1,size=(3,1,1))
        cx=rng.uniform(-.18,.18); cy=rng.uniform(-.15,.15)
        sx=rng.uniform(.36,.7); sy=rng.uniform(.45,.8)
        r=((xx-cx)/sx)**2+((yy-cy)/sy)**2
        m=1/(1+np.exp(np.clip(18*(r-1),-40,40)))
        palette=np.array([[1.1,.75,.3],[.2,-.25,-.7],[-1.1,-1.1,-1.1],
                          [1.4,1.35,1.25],[.4,.4,.45],[-.2,-.65,-.9]])
        tint=palette[rng.integers(len(palette))]+rng.normal(0,.1,3)
        tex=colour_texture(2.3)*.25
        low=field(3)
        if fam in [7,9]:
            coat=(low>rng.uniform(-.3,.5)).astype(float)
            coat=gaussian_filter(coat,.5)
            tex+=coat[None]*rng.uniform(-.9,.9)
        if fam in [8,9]:
            phase=rng.uniform(-3,3)
            stripes=np.sin(rng.uniform(12,28)*xx+phase+field(3)*1.4)
            tex+=np.maximum(stripes,0)[None]*rng.uniform(-.8,-.25)
        obj=tint[:,None,None]+tex-.2*r[None]
        # Soft paired protrusions and facial markings.
        for side in [-1,1]:
            ex=cx+side*sx*.65; ey=cy-sy*.72
            ear=((xx-ex)/(sx*rng.uniform(.2,.55)))**2+((yy-ey)/(sy*rng.uniform(.3,.65)))**2
            em=1/(1+np.exp(np.clip(15*(ear-1),-40,40)))
            back=back*(1-em)+(obj-.15)*em
        out=back*(1-m)+obj*m
        sep=sx*rng.uniform(.32,.52); fy=cy-sy*rng.uniform(.03,.23)
        for side in [-1,1]:
            eyemask=np.exp(-(((xx-cx-side*sep)/(sx*.13))**2+((yy-fy)/(sy*.09))**2)*2)
            out=out*(1-eyemask)+eyemask*rng.uniform(-1.9,-1.1)
        nm=np.exp(-(((xx-cx)/(sx*.16))**2+((yy-cy-sy*.22)/(sy*.11))**2)*2)
        out=out*(1-nm)-1.6*nm
        # Vary resolution without tuning it to any outputs.
        sigma=[0,.35,.7,1.1][k%4]
        if sigma: out=gaussian_filter(out,sigma=(0,sigma,sigma))
        images.append(np.clip(out,-2,2)); family.append(fam)
images=np.asarray(images,dtype=np.float64); family=np.array(family)
np.save('/work/probes.npy',images); np.save('/work/probe_families.npy',family)
for batch in range(20):
    np.save(f'/work/probes_{batch:02d}.npy',images[batch*16:(batch+1)*16])
print('Saved',images.shape,'in 20 fixed batches; 10 families, 32 images each.')
