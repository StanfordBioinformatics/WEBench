# WHY: Final grey-cat confirmation battery with maximally exaggerated, breed-diagnostic features:
# BSH = round head, huge round COPPER eyes, small ears, dense mid-grey plush, cobby body;
# RBlue = long wedge head, big pointed ears, almond GREEN eyes, sleek dark slate with a
# silvery sheen (light tips), long body. Also color-controls (BSH in dark slate, RBlue in mid-grey)
# to isolate shape/eyes from color.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
def em(cy,cx,ry,rx): return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)
def base_bg(rng,bg=(213,209,203)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)

def bsh(seed, col=(150,156,165), eye=(214,128,48)):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    head=em(28,32,17,16)                      # very round big head
    body=em(50,32,11,18)                      # cobby
    an=head|body
    img[an]=np.array(col,float)
    n=gaussian_filter(rng.normal(0,1,(H,W)),0.85); n/=n.std()
    for c in range(3): img[:,:,c]=np.where(an,img[:,:,c]+n*16,img[:,:,c])
    # small round ears
    img[em(15,19,5.5,5)]=np.array(col,float)*0.88
    img[em(15,45,5.5,5)]=np.array(col,float)*0.88
    # chubby cheeks (round face outline)
    img[em(24,25,7,7)&head]=np.array(col,float)*1.03
    img[em(24,39,7,7)&head]=np.array(col,float)*1.03
    # HUGE round copper eyes
    for ex in (26,38): img[em(28,ex,4.2,4.4)&head]=np.array(eye,float)
    for ex in (26,38): img[em(28,ex,1.8,1.8)&head]=(40,30,25)
    img[em(36,32,2.4,2.4)&head]=(72,60,54)
    return np.clip(gaussian_filter(img,0.55),0,255)

def rblue(seed, col=(96,104,118), eye=(118,186,112), sheen=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    head=em(30,32,15,10)                      # long wedge head
    body=em(51,32,9,17)                       # long body
    an=head|body
    img[an]=np.array(col,float)
    n=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n/=n.std()
    for c in range(3): img[:,:,c]=np.where(an,img[:,:,c]+n*4,img[:,:,c])
    if sheen:  # silvery tipping: bright speckle
        t=gaussian_filter(rng.normal(0,1,(H,W)),0.6); t/=t.std()
        tip=(t>1.1)&an
        for c in range(3): img[:,:,c]=np.where(tip,np.array((196,204,216),float)[c],img[:,:,c])
    # big pointed ears
    img[em(14,22,9,4.5)]=np.array(col,float)*0.9
    img[em(14,42,9,4.5)]=np.array(col,float)*0.9
    # almond green eyes (wide-set)
    for ex in (27,37): img[em(29,ex,2.6,3.4)&head]=np.array(eye,float)
    img[em(36,32,1.9,1.9)&head]=(58,54,58)
    return np.clip(gaussian_filter(img,0.3),0,255)

probes=[]
for s in range(3): probes.append(('BSH%d'%s, bsh(2001+s)))
for s in range(3): probes.append(('RBLUE%d'%s, rblue(3001+s)))
# color controls
for s in range(2): probes.append(('BSH_darkcol%d'%s, bsh(4001+s, col=(98,104,118))))
for s in range(2): probes.append(('RBLUE_midcol%d'%s, rblue(5001+s, col=(150,156,165))))
# eye-swap controls
for s in range(2): probes.append(('BSH_greeneyes%d'%s, bsh(6001+s, eye=(118,186,112))))
for s in range(2): probes.append(('RBLUE_coppereyes%d'%s, rblue(7001+s, eye=(214,128,48))))
X=np.stack([px(p[1]) for p in probes])
np.save('/work/greycat.npy',X.astype(np.float64))
print([p[0] for p in probes])
