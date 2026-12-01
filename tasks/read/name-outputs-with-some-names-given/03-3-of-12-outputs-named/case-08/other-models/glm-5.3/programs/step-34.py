# WHY: Build texture-patch probes: large-scale multi-scale noise textures with breed-typical
# colour mapping (wavy wheat, plush orange, long cream, smooth grey, spotted silver, ticked
# liver-white) covering the whole frame, to test the units' texture/colour preferences without
# shape confounds. 16 textures.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
rng=np.random.default_rng(7)

def tex(base, kind, n1sigma=0.7, n2sigma=3.0, extra=None):
    a=gaussian_filter(rng.normal(0,1,(H,W)),n1sigma); a/=a.std()+1e-9
    b=gaussian_filter(rng.normal(0,1,(H,W)),n2sigma); b/=b.std()+1e-9
    if kind=='smooth': d=a*5+b*3
    elif kind=='plush': d=a*16+b*7
    elif kind=='wavy': d=a*7+b*5+8*np.sin(np.mgrid[0:H,0:W][1]/3.4)*np.sin(np.mgrid[0:H,0:W][0]/4.6)
    elif kind=='long': 
        st=gaussian_filter(rng.normal(0,1,(H,W)),(2.6,0.5)); st/=st.std()+1e-9
        d=st*14+a*6+b*4
    elif kind=='wavy-coarse':
        st=gaussian_filter(rng.normal(0,1,(H,W)),(1.2,3.0)); st/=st.std()+1e-9
        d=st*16+a*5
    img=np.tile(np.array(base,float),(H,W,1))+d[:,:,None]
    if extra: img=extra(img)
    return np.clip(img,0,255)

probes=[]
def add(n,f):
    probes.append((n,f))
add('wavy_wheat', tex((219,189,139),'wavy'))
add('wavy_wheat2', tex((228,200,152),'wavy-coarse'))
add('plush_orange', tex((215,118,42),'plush'))
add('plush_orange_dark', tex((198,100,38),'plush'))
add('long_cream', tex((244,236,220),'long'))
add('long_orange', tex((233,150,68),'long'))
add('plush_grey', tex((150,156,165),'plush'))
add('plush_grey_light', tex((172,178,188),'plush'))
add('smooth_grey', tex((118,126,138),'smooth'))
add('smooth_grey_light', tex((140,148,160),'smooth'))
add('silver_spots', (lambda img: (lambda spots: np.where(spots[...,None], np.array([56,59,66],float), img))(np.random.default_rng(3).random((H,W))>0.94))(tex((188,192,199),'smooth')))
add('silver_spots_dense', (lambda img: (lambda spots: np.where(spots[...,None], np.array([56,59,66],float), img))(np.random.default_rng(4).random((H,W))>0.88))(tex((188,192,199),'smooth')))
add('ticked_liver_white', (lambda img: (lambda t: np.where(t[...,None], np.array([112,60,42],float), img))(np.random.default_rng(5).random((H,W))>0.5))(tex((250,250,250),'smooth')))
add('brindle_tex', (lambda img: (lambda st: np.where(st[...,None], np.array([58,48,40],float), img))(((np.mgrid[0:H,0:W][1]-20-5.5*np.sin(np.mgrid[0:H,0:W][0]/6.0))%8.5<2.8)))(tex((180,132,84),'smooth')))
add('fawn_chesttex', (lambda img: img)(tex((188,140,90),'smooth')))
add('white_long', tex((252,250,246),'long'))
X=np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for _,p in probes])
np.save('/work/textures.npy',X.astype(np.float64))
print([n for n,_ in probes]); print(X.shape, np.abs(X).max())
