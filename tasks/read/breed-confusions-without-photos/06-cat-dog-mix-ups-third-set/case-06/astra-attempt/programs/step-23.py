# WHY: Render a predetermined coat-detail probe bank using geometry and breed knowledge only.
# No network, outputs, or scores are read by this code.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
from scipy.special import expit
B=np.load("/work/probe_bank.npy").reshape(32,8,3,64,64)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
bank=[]
for v in range(16):
    geom=np.random.default_rng(202601+v*103)
    # Same framing parameters as the original fixed renderings.
    geom.normal(size=(160,160))
    cx=geom.uniform(-.09,.09)
    cy=(-.02 if v%4 in [0,1] else -.40)+geom.uniform(-.06,.06)
    rx=(.62 if v%4 in [0,1] else .34)*geom.uniform(.92,1.06)
    for j in range(8):
        rng=np.random.default_rng(85000+v*17+j)
        ry=rx*(1.00 if j in [0,3,4,5] else 1.08)
        U=(X-cx)/rx; V=(Y-cy)/ry
        im=zoom((B[v,j].transpose(1,2,0)*.25+.5),(2,2,1),order=1)
        head=expit((1-(U/(1-.12*np.maximum(V,0)))**2-V**2)/.025)
        by=.78 if v%4 in [0,1] else .35
        furry=j in [0,3,4,5,7]
        brx=rx*(1.3 if furry else 1.0); bry=ry*1.7
        body=expit((1-((X-cx)/brx)**2-((Y-by)/bry)**2)/.025)
        # Fixed breed-specific face proportions.
        if j in [3,7]:
            compress=.68 if j==3 else 1.13
            window=np.exp(-((U/.72)**6+((V-.15)/.65)**6))
            sy=Y+(cy+ry*(.15+(V-.15)/compress)-Y)*window
            coords=[(sy+1)*(N-1)/2,(X+1)*(N-1)/2]
            im=np.stack([map_coordinates(im[:,:,c],coords,order=1,mode="nearest") for c in range(3)],-1)
        # Body strands: short coats, soft long coats, and long straight terrier hair.
        lengths={0:3.0,1:.45,2:3.8,3:2.4,4:2.3,5:3.3,6:.45,7:5.5}
        strengths={0:.075,1:.012,2:.085,3:.13,4:.105,5:.065,6:.012,7:.15}
        L=lengths[j]; strength=strengths[j]*(.8 if v%2==0 else 1.2)
        vert=gaussian_filter(rng.normal(size=(N,N)),(L,.48))
        vert/=vert.std()+1e-9
        # Head strands are radial except for the terrier's hanging cheek hair.
        theta=np.arctan2(V,U); rad=np.hypot(U,V)
        tex=rng.normal(size=(128,512))
        tex=gaussian_filter(tex,(2.5 if j!=7 else 4.5,.65))
        tex/=tex.std()+1e-9
        radial=map_coordinates(tex,[np.clip(rad*63,0,127),(theta+np.pi)*511/(2*np.pi)],order=1,mode="wrap")
        if j==7:
            headtex=.8*vert+.2*radial
        else:
            headtex=radial
        eye_y=-.02 if j==3 else -.12
        eye_x=.47 if j in [2,3] else .40
        protect=np.zeros((N,N))
        for s in [-1,1]:
            protect=np.maximum(protect,np.exp(-(((U-s*eye_x)/.29)**4+((V-eye_y)/.23)**4)))
        protect=np.maximum(protect,np.exp(-((U/.27)**4+((V-.38)/.27)**4)))
        detail=(head*headtex*(1-protect)+body*(1-head)*vert)
        im+=strength*detail[...,None]*(.35+.65*np.maximum(im,0))
        # Long hair extends past the head silhouette at cheeks and chin.
        if j in [0,2,3,4,5,7]:
            angle=np.arctan2(V-.1,U)
            edge=1-(U/(1-.12*np.maximum(V,0)))**2-V**2
            fringe=expit((edge+.07+.035*headtex)/.035)*(1-head)
            fringe*=expit((V+.60)*10)
            if j==7:
                coat=np.array([.58,.40,.23])
            elif j in [0,5]:
                coat=np.array([.78,.74,.66])
            elif j==2:
                coat=np.array([.15,.13,.12])
            else:
                # Local colors from the image preserve the predeclared palette.
                coat=gaussian_filter(im,(3,3,0))
            im=im*(1-fringe[...,None]*.65)+np.clip(coat+strength*headtex[...,None],0,1)*fringe[...,None]*.65
        # Terrier's broad steel-gray saddle and long tan legs.
        if j==7:
            saddle=body*(1-head)*expit((np.abs(X-cx)/brx-.30)*11)
            gray=np.array([.20,.21,.22])+(strength*.65*vert)[...,None]
            im=im*(1-.55*saddle[...,None])+np.clip(gray,0,1)*(.55*saddle[...,None])
        im=np.clip(im,0,1)
        im=gaussian_filter(im,(.28,.28,0))
        im=zoom(im,(.5,.5,1),order=1)
        bank.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
bank=np.stack(bank)
np.save("/work/coat_bank.npy",bank)
for k in range(8):
    np.save(f"/work/coat_{k:02d}.npy",bank[k*16:(k+1)*16])
print("Fixed coat-detail bank",bank.shape,bank.min(),bank.max())
