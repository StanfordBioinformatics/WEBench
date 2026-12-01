# WHY: Construct a predetermined, unlabelled synthetic probe set; no network is evaluated or fitted.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(114209)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=np.array([[.12,.10,.09],[.83,.79,.70],[.62,.36,.16],[.39,.40,.42],
                   [.68,.53,.48],[.23,.13,.08],[.93,.91,.84],[.52,.32,.19]])
images=[]; metadata=[]
def ellipse(cx,cy,rx,ry):
    return ((xx-cx)/rx)**2+((yy-cy)/ry)**2
def triangle(pts):
    p=np.array(pts); v=[]
    for k in range(3):
        a=p[k]; b=p[(k+1)%3]
        v.append((xx-a[0])*(b[1]-a[1])-(yy-a[1])*(b[0]-a[0]))
    return (np.minimum.reduce(v)>=0)|(np.maximum.reduce(v)<=0)
for n in range(256):
    color=n%8; ear=(n//8)%4; pattern=(n//32)%4; fluffy=(n//128)
    bg=np.array([.28,.35,.22])+rng.normal(0,.09,3)
    bgfield=gaussian_filter(rng.normal(size=(64,64)),5)
    bgfield/=bgfield.std()
    im=np.broadcast_to(bg[:,None,None],(3,64,64)).copy()+.045*bgfield
    cx=rng.uniform(-.09,.09); cy=rng.uniform(-.13,.03)
    rx=rng.uniform(.40,.51); ry=rng.uniform(.43,.55)
    coarse=gaussian_filter(rng.normal(size=(64,64)),1.0)
    coarse/=coarse.std()
    fine=rng.normal(size=(64,64))
    fur=.045*coarse+.018*fine
    head=ellipse(cx,cy,rx,ry)
    if fluffy: head+=.10*coarse
    body=ellipse(cx,cy+.66,rx*1.27,.65)
    mask=np.maximum(np.clip((1-head)*12,0,1),np.clip((1-body)*12,0,1))
    if ear<2:
        for side in [-1,1]:
            e=triangle([(cx+side*rx*.98,cy-.08),
                        (cx+side*rx*(.92 if ear==0 else 1.15),cy-ry*(1.65 if ear==0 else 2.05)),
                        (cx+side*rx*.20,cy-ry*.65)])
            mask=np.maximum(mask,gaussian_filter(e.astype(float),.5))
    else:
        for side in [-1,1]:
            e=ellipse(cx+side*rx*.96,cy-.02,rx*.39,ry*(.93 if ear==2 else 1.25))
            mask=np.maximum(mask,np.clip((1-e)*12,0,1))
    coat=np.broadcast_to(palettes[color,:,None,None],(3,64,64)).copy()
    light=1+.12*(-xx)+.07*(-yy)-.15*np.clip(head,0,1)
    coat=coat*light+fur
    if pattern==1:
        patch=np.exp(-((xx-cx)/(rx*.28))**2)*(.6+.4*(yy>cy))
        coat=coat*(1-patch*.8)+np.array([.88,.86,.80])[:,None,None]*patch*.8
    if pattern==2:
        patch=np.clip((ellipse(cx,cy+.10,rx*.65,ry*.50)-.5)*2,0,1)
        coat=coat*(.45+.55*patch)
    if pattern==3:
        patch=(np.sin((xx-cx)*30+coarse*.8)+np.cos((yy-cy)*27))>1.2
        coat=coat*(1-.45*patch)
    im=im*(1-mask)+np.clip(coat,0,1)*mask
    # Soft eyes, muzzle, and nose provide fixed portrait-like geometry.
    for side in [-1,1]:
        ex=cx+side*rx*.43; ey=cy-ry*.12
        eye=np.exp(-2*ellipse(ex,ey,rx*.18,ry*.12))
        iris=np.array([.30,.33,.21]) if color%3 else np.array([.26,.39,.46])
        im=im*(1-eye*.9)+iris[:,None,None]*eye*.9
        pupil=np.exp(-2*ellipse(ex,ey,rx*.075,ry*.09))
        im=im*(1-pupil*.95)+.025*pupil
        glint=np.exp(-3*ellipse(ex-rx*.035,ey-ry*.03,rx*.025,ry*.025))
        im=im*(1-glint*.75)+.8*glint*.75
    muzzle=np.exp(-ellipse(cx,cy+ry*.35,rx*.48,ry*.26)*2)
    mc=np.clip(palettes[color]*1.16+.05,0,1)
    im=im*(1-muzzle*.3)+mc[:,None,None]*muzzle*.3
    nose=np.exp(-2*ellipse(cx,cy+ry*.30,rx*.13,ry*.095))
    im=im*(1-nose*.95)+.035*nose
    mouth=np.exp(-((yy-(cy+ry*.48+.1*(xx-cx)**2))/(ry*.018))**2)*np.exp(-((xx-cx)/(rx*.25))**6)
    im=im*(1-mouth*.45)
    im=gaussian_filter(im,(0,rng.uniform(.25,.55),rng.uniform(.25,.55)))
    im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
    images.append(((im-.5)/.25).astype(np.float32))
    metadata.append([color,ear,pattern,fluffy])
images=np.stack(images)
for k in range(16): np.save(f'/work/probe_{k:02d}.npy',images[k*16:(k+1)*16])
np.save('/work/probe_metadata.npy',np.array(metadata))
print('Prepared',images.shape,'range',images.min(),images.max(),'in 16 fixed batches.')
