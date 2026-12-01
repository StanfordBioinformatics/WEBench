# WHY: Build fixed contextual, fur-textured scene probes without using any EXECUTE results.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(220117)
por=np.load("/work/portraits.npy").reshape(32,16,3,64,64)
coats=np.array([[.88,.86,.81],[.60,.43,.29],[.85,.79,.63],[.60,.36,.19],
 [.44,.46,.48],[.70,.51,.32],[.59,.56,.48],[.86,.83,.77],
 [.80,.73,.59],[.58,.57,.53],[.62,.40,.22],[.50,.41,.30],
 [.12,.105,.09],[.86,.80,.67],[.78,.47,.20],[.69,.58,.42]])
fluff=np.array([.15,.05,.65,.10,.40,.10,.15,.05,.95,.95,.80,.85,.05,1.,1.,.08])
cats={2,4,6,11,13}
N=128; Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
scenes=[]
for variation in range(16):
 for j in range(16):
    size=[.58,.72,.85,1.05][variation%4]
    hx=rng.uniform(-.16,.16); hy=-.32+rng.uniform(-.10,.10)
    # Backgrounds: grass, earth, cool interior and warm carpet.
    bg=np.array([[.27,.34,.17],[.47,.39,.29],[.48,.51,.52],[.61,.52,.40]])[(variation//4)%4]
    z=gaussian_filter(rng.normal(size=(3,N,N)),(0,4,4))
    z/=z.std()
    im=np.clip(bg[:,None,None]+.065*z+.05*Y,0,1)
    # A textured body and forelegs, shaded as rounded masses.
    coat=coats[j]*rng.uniform(.9,1.1)
    bodywidth=(.37 if j in cats else .43)*size
    if j in [0,10,15]: bodywidth*=1.13
    body=((X-hx)/(bodywidth))**2+((Y-.45)/(.66*size))**2
    fur=gaussian_filter(rng.normal(size=(N,N)),(.65,.25))
    fur/=fur.std()
    broad=gaussian_filter(rng.normal(size=(N,N)),3)
    broad/=broad.std()
    F=.035*fur+.035*broad
    bodycol=np.broadcast_to(coat[:,None,None],(3,N,N)).copy()
    if j in [6,11]:
        stripe=(.5+.5*np.sin(40*(X-hx)+4*np.sin(8*Y)))**7
        bodycol-=.20*stripe
    if j==7:
        spots=gaussian_filter(rng.normal(size=(N,N)),1.5)
        spots=(spots>np.quantile(spots,.80))
        bodycol[:,spots]*=.35
    if j==9:
        bodycol-=.15*(.5+.5*np.sin(40*X+7*Y))**4
    if j==12:
        bodycol+=.12*np.exp(-((Y-.75)/.25)**2)
    shade=.1*np.sqrt(np.maximum(0,1-np.minimum(body,1)))-.10*np.maximum(X-hx,0)
    mask=np.clip((1-body)*15+.5+fluff[j]*fur*.6,0,1)
    im=im*(1-mask)+np.clip(bodycol+F+shade,0,1)*mask
    for side in [-1,1]:
        leg=((X-hx-side*bodywidth*.50)/(bodywidth*.28))**2+((Y-.74)/(.31*size))**2
        lm=np.clip((1-leg)*15+.5,0,1)
        lc=coat*.86
        if j in [0,2,7]: lc=np.array([.84,.81,.75])
        if j==12: lc=np.array([.48,.28,.13])
        im=im*(1-lm)+(lc[:,None,None]+F*.7)*lm
    # Resample a prebuilt portrait into the scene, including its ears.
    px=(X-hx)/size
    py=(Y-hy)/size
    gy=(py+1)*31.5; gx=(px+1)*31.5
    src=(por[variation,j]+2)/4
    head=np.array([map_coordinates(src[c],[gy,gx],order=1,mode="nearest") for c in range(3)])
    hm=np.clip((1-(px/.88)**2-((py+.06)/1.03)**2)*15+.5,0,1)
    # Blend edges with fur-like radial irregularity, leaving facial features intact.
    radial=np.arctan2(py+.04,px)
    radius=np.sqrt(px**2+(py+.04)**2)
    fringe=np.sin(83*radial+6*radius)+.5*np.sin(149*radial-12*radius)
    hm=np.clip(hm+.09*fluff[j]*fringe*(hm>0)*(hm<1),0,1)
    im=im*(1-hm)+head*hm
    # Fine directional fur texture on the head, stronger for long-haired breeds.
    safe=(radius<.72)&(radius>.30)
    texture=.016*(1+fluff[j])*np.sin(100*radial+26*radius+2*broad)
    im+=texture*safe*hm
    # Vary camera softness, exposure and final pixel sampling.
    im=gaussian_filter(im,(0,.45+.15*(variation%3),.45+.15*(variation%3)))
    im=np.clip(im*rng.uniform(.92,1.08)+rng.normal(0,.006,im.shape),0,1)
    gy2,gx2=np.mgrid[0:N-1:64j,0:N-1:64j]
    small=np.array([map_coordinates(im[c],[gy2,gx2],order=1) for c in range(3)])
    scenes.append((small-.5)/.25)
scenes=np.array(scenes,np.float32)
np.save("/work/scenes.npy",scenes)
for b in range(16): np.save(f"/work/scene_{b:02d}.npy",scenes[b*16:(b+1)*16])
print("Saved",scenes.shape,"range",scenes.min(),scenes.max())
