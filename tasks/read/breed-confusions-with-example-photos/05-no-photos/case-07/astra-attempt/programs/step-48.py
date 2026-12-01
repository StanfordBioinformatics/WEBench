# WHY: Render a predeclared anatomical cat-face study from general breed knowledge.
# No weights, logits, or optimization are used to construct these images.
import numpy as np, json
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path

N=160
Y0,X0=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cat_ids=[2,5,6,7]
def catface(j,coat,view,bgnum):
    rng=np.random.default_rng(818718+1000*j+100*coat+10*view+bgnum)
    z=[1.0,1.0,1.0,1.18,.87][view]
    angle=[0,.12,-.12,.025,-.04][view]
    X=(X0*np.cos(angle)+Y0*np.sin(angle))/z
    Y=(-X0*np.sin(angle)+Y0*np.cos(angle))/z+.08
    def ns(s):
        a=gaussian_filter(rng.normal(size=(N,N)),s)
        return a/(a.std()+1e-8)
    bg=np.array([.52,.49,.45]) if bgnum==0 else np.array([.30,.35,.34])
    im=np.broadcast_to(bg,(N,N,3)).copy()+ns(12)[:,:,None]*.05
    white=np.array([.88,.865,.82])
    points=np.array([[.20,.155,.13],[.40,.39,.38],[.43,.295,.22],[.31,.25,.22]])
    point=points[coat]
    if j==5:
        base=np.array([[.85,.83,.79],[.55,.55,.56],[.73,.49,.29],[.77,.69,.56]])[coat]
    elif j==7: base=np.array([.76,.70,.60])
    else: base=np.array([.88,.85,.78])
    rx={2:.51,5:.56,6:.52,7:.40}[j]
    ry={2:.45,5:.45,6:.47,7:.49}[j]
    R=np.sqrt((X/rx)**2+(Y/ry)**2)
    T=np.arctan2(Y/ry,X/rx)
    # Polar texture produces fine fur strands extending away from the face.
    polar=gaussian_filter(rng.normal(size=(100,512)),(2.7,.65),mode="wrap")
    fur=map_coordinates(polar,[np.clip(R*35,0,99),(T+np.pi)/(2*np.pi)*511],order=1,mode="wrap")
    fur/=fur.std()+1e-8
    fine=ns(.6)
    amp={2:.045,5:.065,6:.05,7:.018}[j]
    texture=amp*(.65*fur+.35*fine)
    edgewave=ns(1.2)*({2:.05,5:.085,6:.06,7:.012}[j])
    def put(mask,color,txt=1,shade=None):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade is not None: c=c*shade[:,:,None]
        c=c+txt*texture[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+a*c
    def ellipse(cx,cy,ax,ay,color,txt=1,soft=.025):
        d=((X-cx)/ax)**2+((Y-cy)/ay)**2
        m=np.clip((1-d)/soft,0,1)
        put(m,color,txt)
        return m
    def triangle(vertices):
        (x1,y1),(x2,y2),(x3,y3)=vertices
        den=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
        a=((y2-y3)*(X-x3)+(x3-x2)*(Y-y3))/den
        b=((y3-y1)*(X-x3)+(x1-x3)*(Y-y3))/den
        c=1-a-b
        return np.clip(np.minimum(np.minimum(a,b),c)*35,0,1)
    # Neck and ruff behind head.
    body=((X/.64)**2+((Y-.69)/.75)**2)
    bm=np.clip((1-body+edgewave)*15,0,1)
    put(bm,base,1,.91-.10*X-.05*Y)
    if j in [2,6]:
        ellipse(0,.68,.43,.50,white,1.1)
    # Ear height and width reflect round-headed versus wedge-headed breeds.
    eh={2:.34,5:.23,6:.36,7:.46}[j]
    ex={2:.37,5:.38,6:.38,7:.33}[j]
    for s in [-1,1]:
        verts=[(s*(ex-.20),-.25),(s*(ex+.17),-.25),(s*(ex+.04),-.42-eh)]
        m=triangle(verts)
        ec=base*.87 if j==5 else point*.82
        put(m,ec,1)
        iv=[(s*(ex-.105),-.30),(s*(ex+.09),-.30),(s*(ex+.025),-.37-eh*.75)]
        put(triangle(iv),ec*.75+np.array([.08,.045,.04]),.6)
        # Fine pale ear hair.
        put(m*np.clip(fur-1.2,0,.3),base*.8,.5)
    # Wedge taper below the eyes, strongest for Siamese.
    taper=1-({2:.10,5:.02,6:.12,7:.34}[j])*np.clip((Y+.05)/.5,0,1)
    rr=(X/(rx*taper))**2+(Y/ry)**2
    hm=np.clip((1-rr+edgewave)*18,0,1)
    color=np.broadcast_to(base,(N,N,3)).copy()
    if j!=5:
        extent={2:.78,6:.90,7:1.04}[j]
        d=(X/(rx*extent))**2+((Y-.015)/(ry*.96))**2
        pm=np.clip((1.18-d)*2,0,1)
        if j==6:
            # Include bicolor, mitted and colorpoint Ragdolls by a fixed schedule.
            if view in [0,1,3]:
                vwidth=.035+.58*np.maximum(Y+.33,0)
                pm*=np.clip((abs(X)-vwidth)/.065,0,1)
            elif view==2:
                pm*=1-np.exp(-((X/.27)**2+((Y-.28)/.15)**2))
        color=color*(1-pm[:,:,None])+point*pm[:,:,None]
    elif coat in [2,3]:
        # Mild forehead tabby shading on warm coats.
        lines=(.5+.5*np.cos(24*X+1.5*np.sin(9*Y)))*np.exp(-((Y+.25)/.16)**2)
        color*=1-.14*lines[:,:,None]
    shade=.80+.23*np.sqrt(np.clip(1-rr,0,1))-.10*X-.035*Y
    put(hm,color,1,shade)
    ey=-.07 if j!=5 else -.025
    eyex={2:.225,5:.245,6:.225,7:.205}[j]
    erx={2:.115,5:.132,6:.12,7:.115}[j]
    ery={2:.071,5:.091,6:.075,7:.062}[j]
    # Eyes: dark lid, colored spherical iris, pupil, catchlights.
    for s in [-1,1]:
        cx=s*eyex; cy=ey
        dy=Y-cy+s*(X-cx)*({2:.10,5:.0,6:.10,7:.22}[j])
        dx=X-cx
        e=(dx/erx)**2+(dy/ery)**2
        put(np.clip((1.25-e)*18,0,1),[.07,.06,.055],.15)
        put(np.clip((1.0-e)*18,0,1),[.31,.31,.27],.05)
        ir=np.sqrt((dx/(ery*.97))**2+(dy/(ery*.97))**2)
        ia=np.clip((1-ir)*25,0,1)*np.clip((1-e)*18,0,1)
        iris=np.array([.30,.57,.73]) if j!=5 else (
             np.array([.72,.49,.16]) if coat!=3 else np.array([.45,.57,.28]))
        rings=.78+.22*np.clip(1-ir,0,1)+.09*np.sin(np.arctan2(dy,dx)*37)
        put(ia,iris[None,None,:]*rings[:,:,None],.08)
        pupil=((dx/(ery*.25))**2+(dy/(ery*.80))**2)
        put(np.clip((1-pupil)*20,0,1),[.018,.019,.019],0)
        ellipse(cx-ery*.25,cy-ery*.31,ery*.22,ery*.19,[.93,.94,.93],0)
        ellipse(cx+ery*.21,cy+ery*.33,ery*.09,ery*.07,[.64,.72,.76],0)
        # Eye sockets and brow shadows are localized, rather than outlines.
        brow=np.exp(-((dx/(erx*1.4))**2+((dy+ery*1.20)/.025)**2))*.20
        put(brow,[.12,.105,.09],.3)
    ny={2:.225,5:.065,6:.245,7:.285}[j]
    # Whisker pads; the Persian muzzle is much shorter and wider.
    muzzle=base*.92 if j==5 else (white if j==6 and view in [0,1,2,3] else point*1.25)
    for s in [-1,1]:
        ellipse(s*(.105 if j==5 else .085),ny+.065,
                .15 if j==5 else .125,.095,muzzle,.8,.08)
    nosecol=np.array([.53,.31,.30]) if j==5 or (j==6 and view in [0,1,3]) else np.array([.13,.095,.08])
    nose=triangle([(-.067,ny-.026),(.067,ny-.026),(0,ny+.042)])
    put(nose,nosecol,.12)
    ellipse(-.025,ny-.012,.018,.009,nosecol*1.4,0)
    # Nostrils, philtrum, tiny whisker follicles.
    for s in [-1,1]:
        ellipse(s*.045,ny+.003,.013,.009,[.06,.045,.04],0)
    mouth=np.exp(-(X/.008)**2-((Y-ny-.065)/.043)**2)*.7
    put(mouth,[.10,.085,.075],0)
    for s in [-1,1]:
        for a in range(3):
            ellipse(s*(.075+.035*a),ny+.07+(a%2)*.035,.006,.006,muzzle*.35,0)
        for t in [-.03,.018,.065]:
            line=Y-(ny+.10+t+s*.13*(X-s*.13))
            mask=np.exp(-(line/.003)**2)*((s*X>.13)&(s*X<.58))*.32
            put(mask,white,0)
    im*=rng.uniform(.90,1.08)
    im*=rng.uniform(.96,1.04,(1,1,3))
    im=gaussian_filter(im,(.5,.5,0))
    # Area-style reduction, using interpolation to 64 pixels.
    from scipy.ndimage import zoom
    im=zoom(np.clip(im,0,1),(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

imgs=[]; meta=[]
for bg in range(2):
    for view in range(5):
        for coat in range(4):
            for j in cat_ids:
                imgs.append(catface(j,coat,view,bg))
                meta.append(dict(breed=j,coat=coat,view=view,background=bg))
imgs=np.stack(imgs)
for p in range(10):
    np.save(f"/work/cat_batch_{p:02d}.npy",imgs[16*p:16*(p+1)].reshape(16,-1))
np.save("/work/cat_faces.npy",imgs)
Path("/work/cat_meta.json").write_text(json.dumps(meta))
print("Fixed factorial study:",imgs.shape,"40 faces per cat breed.")
print("All 160 images constructed without reading network weights or results.")
