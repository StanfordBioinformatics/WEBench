# WHY: Build a fixed, unlabelled whole-body probe family; construction does not use EXECUTE outputs.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(817204)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
pal=np.array([[.075,.065,.06],[.89,.87,.80],[.63,.34,.13],[.39,.40,.42],
              [.65,.49,.43],[.26,.13,.075],[.97,.95,.88],[.72,.47,.23]])
def tri(vertices):
    vv=[]
    for k in range(3):
        a=np.array(vertices[k]); b=np.array(vertices[(k+1)%3])
        vv.append((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))
    return ((np.minimum.reduce(vv)>=0)|(np.maximum.reduce(vv)<=0)).astype(float)
imgs=[]
for n in range(128):
    color=n%8; longlegs=(n//8)%2; pointed=(n//16)%2
    shaggy=(n//32)%2; patch=(n//64)%2
    noise=gaussian_filter(rng.normal(size=(64,64)),.8); noise/=noise.std()
    coarse=gaussian_filter(rng.normal(size=(64,64)),3); coarse/=coarse.std()
    bg=np.array([.25,.34,.17])[:,None,None]+.045*coarse+.015*noise
    bg=np.broadcast_to(bg,(3,64,64)).copy()
    sky=np.clip((-Y-.3)*2,0,.45)
    im=bg*(1-sky)+np.array([.58,.62,.63])[:,None,None]*sky
    coat=pal[color]
    def paint_ellipse(cx,cy,rx,ry,col,rough=0):
        global im
        u=(X-cx)/rx; v=(Y-cy)/ry; r=u*u+v*v
        a=np.clip((1-r+rough*noise)*12,0,1)
        zz=np.sqrt(np.maximum(0,1-r))
        shade=.62+.32*zz-.10*u-.12*v
        tex=.020*noise+.012*rng.normal(size=(64,64))
        material=np.asarray(col)[:,None,None]*shade+tex
        im=im*(1-a)+np.clip(material,0,1)*a
    # Ground shadow, far legs, and tail.
    shadow=np.exp(-((X+.05)/.78)**2-((Y-.72)/.09)**2)
    im*=1-.30*shadow
    leglen=.43 if longlegs else .25
    bodycy=.22 if longlegs else .34
    for lx in [-.40,.23]:
        paint_ellipse(lx,bodycy+.28,.075,leglen,coat*.67,.025*shaggy)
    for t in np.linspace(0,1,13):
        tx=-.60-.14*t+.12*t*t
        ty=bodycy-.05-.42*t+.10*np.sin(np.pi*t)
        paint_ellipse(tx,ty,.045+.018*shaggy,.055,coat,.035*shaggy)
    paint_ellipse(-.10,bodycy,.59,.255+.035*shaggy,coat,.055*shaggy)
    if patch:
        paint_ellipse(-.06,bodycy+.15,.47,.11,np.maximum(coat,.76),.025*shaggy)
    for lx in [-.47,.25]:
        paint_ellipse(lx,bodycy+.29,.087+.025*shaggy,leglen,coat,.04*shaggy)
        paint_ellipse(lx+.035,bodycy+.29+leglen*.82,.12,.065,coat,.025*shaggy)
    # Neck and profile head, with a visible muzzle.
    paint_ellipse(.35,bodycy-.17,.20,.31,coat,.04*shaggy)
    hy=bodycy-.43
    paint_ellipse(.45,hy,.235,.235,coat,.06*shaggy)
    muzzlecol=np.maximum(coat,.73) if patch else coat*.94
    paint_ellipse(.63,hy+.07,.23,.125+.035*shaggy,muzzlecol,.06*shaggy)
    if pointed:
        for ex in [.30,.47]:
            a=gaussian_filter(tri([(ex-.09,hy-.10),(ex+.025,hy-.48),(ex+.12,hy-.11)]),.45)
            ec=coat[:,None,None]*(.7+.1*noise)
            im=im*(1-a)+np.clip(ec,0,1)*a
    else:
        paint_ellipse(.32,hy+.015,.13,.27,coat*.79,.04*shaggy)
    if shaggy:
        paint_ellipse(.61,hy+.17,.17,.15,muzzlecol*.9,.08)
        paint_ellipse(.51,hy-.055,.13,.065,coat*1.05,.08)
    paint_ellipse(.80,hy+.045,.056,.053,[.035,.03,.028])
    paint_ellipse(.525,hy-.035,.037,.031,[.035,.028,.019])
    paint_ellipse(.518,hy-.044,.009,.008,[.66,.66,.61])
    # Fixed family includes mild camera blur, translation, and horizontal orientation changes.
    im=gaussian_filter(im,(0,.35,.35))
    if n%3==0: im=im[:,:,::-1]
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    imgs.append(((im-.5)/.25).astype(np.float32))
imgs=np.stack(imgs)
for k in range(8): np.save(f'/work/body_{k:02d}.npy',imgs[k*16:k*16+16])
print('Prepared',imgs.shape,'as eight fixed batches.')
