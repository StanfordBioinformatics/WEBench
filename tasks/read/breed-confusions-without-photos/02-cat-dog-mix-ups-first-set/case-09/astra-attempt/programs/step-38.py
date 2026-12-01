# WHY: Construct an independent, fixed anatomical cat-probe set from breed descriptions, without evaluating or optimizing against the network.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter, map_coordinates
os.makedirs("/work/catprobes",exist_ok=True)
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def C(x): return np.asarray(x,float)/255.
def render(j,coat_id,setting):
    rng=np.random.default_rng(71093+coat_id*431+setting*9767)
    scales=[.96,.85,.72,.64,.90,.78,.69,.58]
    scale=scales[setting]
    centerx=[0,-.07,.08,-.04,.07,-.08,.02,0][setting]
    centery=[.08,0,-.12,-.23,.06,-.08,-.18,-.32][setting]
    roll=[0,.06,-.06,.025,-.07,.045,.08,-.04][setting]
    xx=(X-centerx)/scale; yy=(Y-centery)/scale
    x=xx*np.cos(roll)+yy*np.sin(roll)
    y=-xx*np.sin(roll)+yy*np.cos(roll)
    coarse=gaussian_filter(rng.normal(size=(N,N)),11)
    coarse/=coarse.std()
    mid=gaussian_filter(rng.normal(size=(N,N)),2)
    mid/=mid.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.35)
    fine/=fine.std()
    bg=[C([133,140,111]),C([149,130,109]),C([174,172,162]),C([115,128,140])][setting%4]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=.042*coarse[:,:,None]+.008*mid[:,:,None]+.03*Y[:,:,None]
    light=(-.43 if setting<4 else .43)
    pointcols=[C([66,46,34]),C([79,70,66]),C([109,75,51]),C([83,78,75]),C([54,40,33]),C([93,63,42])]
    coats=[C([224,211,184]),C([224,222,211]),C([225,211,185]),C([224,220,214]),C([232,222,202]),C([212,192,159])]
    base=coats[coat_id]; point=pointcols[coat_id]
    if j==5:
        base=[C([229,226,217]),C([141,147,154]),C([199,166,119]),C([81,87,97]),C([227,218,198]),C([178,133,83])][coat_id]
        point=base*.85
    # Polar fibre texture: fixed fur geometry, not a learned image generator.
    tex=rng.normal(size=(512,1024))
    tex=gaussian_filter(tex,(4 if j!=7 else 1.4,.48),mode="wrap")
    tex/=tex.std()
    def fibre(cx,cy,rx,ry):
        a=(x-cx)/rx; b=(y-cy)/ry
        rad=np.sqrt(a*a+b*b)
        ang=np.arctan2(b,a)
        return map_coordinates(tex,np.array([rad*220,((ang+np.pi)/(2*np.pi))*1023]),order=1,mode="wrap")
    def paint(alpha,col,shade=1.0,texture=None):
        nonlocal im
        a=np.clip(alpha,0,1)
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3))
        sh=np.asarray(shade)
        if sh.ndim==0: sh=np.full((N,N),sh)
        v=col*sh[:,:,None]
        if texture is not None: v=v+texture[:,:,None]
        im=im*(1-a[:,:,None])+np.clip(v,0,1)*a[:,:,None]
    def ellipse(cx,cy,rx,ry,col,fur=0.,texamp=.018,rot=0.,lighted=True):
        a=(x-cx)*np.cos(rot)+(y-cy)*np.sin(rot)
        b=-(x-cx)*np.sin(rot)+(y-cy)*np.cos(rot)
        r=(a/rx)**2+(b/ry)**2
        alpha=np.clip((1-r+fur*(.55*fine+.45*mid))*65*scale,0,1)
        z=np.sqrt(np.maximum(0,1-r))
        shade=np.clip(.75+.23*z+light*.22*a/rx-.10*b/ry,.45,1.1) if lighted else 1.
        ft=fibre(cx,cy,rx,ry)
        paint(alpha,col,shade,texamp*(.75*ft+.25*fine))
    def tri(pts,col):
        cross=[(x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]) for a,b in zip(pts,pts[1:]+pts[:1])]
        mask=np.logical_and.reduce([q>=0 for q in cross])|np.logical_and.reduce([q<=0 for q in cross])
        paint(gaussian_filter(mask.astype(float),.5),col,.91,.012*fine)
    def line(x1,y1,x2,y2,w,col,alpha=1.):
        vx=x2-x1; vy=y2-y1
        t=np.clip(((x-x1)*vx+(y-y1)*vy)/(vx*vx+vy*vy+1e-12),0,1)
        d=np.sqrt((x-x1-t*vx)**2+(y-y1-t*vy)**2)
        paint(np.clip((w-d)*N*scale,0,1)*alpha,col)
    long=(j!=7)
    # Chest and body, with anatomically distinct ruff and neck proportions.
    bodyrx=.65 if long else .40
    ellipse(.05,1.26,bodyrx,.98,base,.09 if long else .008,.027 if long else .012)
    if j==7:
        ellipse(0,.70,.245,.58,base,.008,.012)
    for side in [-1,1]:
        ellipse(side*(.27 if long else .21),1.53,.145 if long else .11,.64,base,.045 if long else .006)
        ellipse(side*(.27 if long else .21),2.09,.20,.13,C([232,227,216]) if j in [2,6] else point,.025)
    # Ruffs and skulls differ independently of point colour.
    if j in [2,6]:
        ellipse(0,.19,.68 if j==2 else .63,.68,base,.10,.040)
        rx,ry=(.50,.46) if j==2 else (.52,.47)
    elif j==5:
        ellipse(0,.10,.76,.73,base,.12,.044)
        rx,ry=.60,.53
    else:
        rx,ry=.43,.47
    for side in [-1,1]:
        if j==7:
            pts=[(side*.17,-.32),(side*.63,-.91),(side*.56,-.02)]
            inner=[(side*.27,-.32),(side*.55,-.76),(side*.49,-.13)]
        elif j==5:
            pts=[(side*.29,-.35),(side*.46,-.67),(side*.61,-.27)]
            inner=[(side*.37,-.36),(side*.46,-.56),(side*.53,-.32)]
        else:
            pts=[(side*.20,-.34),(side*.46,-.76),(side*.57,-.21)]
            inner=[(side*.31,-.36),(side*.45,-.64),(side*.49,-.27)]
        tri(pts,point)
        tri(inner,point*.64+C([21,9,14]))
    # Face albedo and a wedge-shaped Siamese lower jaw.
    if j!=5:
        mr=(x/(.43 if j==2 else .49 if j==6 else .53))**2+((y+.015)/(.40 if j==2 else .46))**2
        m=np.clip((1.16-mr)*3.1,0,1)
        face=base[None,None,:]*(1-m[:,:,None])+point[None,None,:]*m[:,:,None]
        # The bridge, brows and muzzle carry natural low-frequency colour variations.
        glow=np.exp(-((x/.16)**2+((y-.04)/.29)**2))*.05
        face=np.clip(face+glow[:,:,None],0,1)
        if j==6 and coat_id not in [2,5]:
            vmask=np.clip((.045+.70*np.maximum(y+.22,0)-np.abs(x))*45,0,1)
            face=face*(1-vmask[:,:,None])+C([235,232,223])*vmask[:,:,None]
    else:
        face=np.broadcast_to(base,(N,N,3)).copy()
    if j==7:
        # Width tapers below the eyes; apple-headed variants remain rounder.
        width=rx*(1-(.40 if coat_id%2==0 else .20)*np.clip((y+.06)/.55,0,1))
        rr=(x/width)**2+(y/ry)**2
        alpha=np.clip((1-rr+.006*fine)*65*scale,0,1)
        z=np.sqrt(np.maximum(0,1-rr))
        shade=np.clip(.76+.25*z+light*.22*x/rx-.10*y/ry,.45,1.10)
        paint(alpha,face,shade,.010*fibre(0,0,rx,ry))
    else:
        ellipse(0,0,rx,ry,face,.025 if j!=5 else .05,.023)
    # Muzzle pads and chin.
    muzzle=point*1.10 if j in [2,7] or (j==6 and coat_id in [2,5]) else base
    if j==6 and coat_id not in [2,5]: muzzle=C([237,233,224])
    my=.23 if j!=5 else .17
    mrx=.15 if j!=5 else .18
    ellipse(-.10,my,mrx,.12,muzzle,.012,.009)
    ellipse(.10,my,mrx,.12,muzzle,.012,.009)
    ellipse(0,my+.11,.16,.08,muzzle,.02,.014)
    # Reflective blue eyes for pointed cats; large copper eyes for Persian.
    ey=.015 if j==5 else -.08
    ex=.245 if j==5 else (.205 if j==7 else .223)
    erx=.120 if j==5 else (.115 if j==7 else .106)
    ery=.087 if j==5 else (.060 if j==7 else .072)
    iris=C([84,145,172]) if j!=5 else C([185,136,47])
    for side in [-1,1]:
        rot=-side*(.13 if j==7 else .04)
        ellipse(side*ex,ey,erx*1.18,ery*1.19,point*.52,.0,.002,rot)
        ellipse(side*ex,ey,erx,ery,iris,0,.001,rot)
        ellipse(side*ex,ey,.027 if j==5 else .017,ery*.93,C([8,15,18]),0,0)
        ellipse(side*ex-.026,ey-.026,.021,.016,C([243,246,239]),0,0,lighted=False)
        ellipse(side*ex+.022,ey+.018,.009,.006,C([164,189,196]),0,0,lighted=False)
    ny=.105 if j==5 else .20
    nose=C([169,112,111]) if j==5 or (j==6 and coat_id not in [2,5]) else C([43,27,27])
    tri([(-.065,ny),(.065,ny),(0,ny+.061)],nose)
    ellipse(-.022,ny+.012,.015,.005,nose*1.7,0,0,lighted=False)
    line(0,ny+.05,0,ny+.12,.009,C([50,35,32]))
    line(0,ny+.12,-.083,ny+.15,.008,C([50,35,32]),.8)
    line(0,ny+.12,.083,ny+.15,.008,C([50,35,32]),.8)
    for side in [-1,1]:
        for k in range(4):
            line(side*.17,my+.015*k,side*(.69+.035*k),my-.13+.10*k,.004,C([237,232,218]),.52)
    # Fixed sensor and optical effects.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(.42,.42,0))
    im=np.clip(im+.003*rng.normal(size=im.shape),0,1)
    im=im.reshape(64,3,64,3,3).mean(axis=(1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
images=[];meta=[]
for setting in range(8):
    for coat_id in range(6):
        for j in [2,5,6,7]:
            images.append(render(j,coat_id,setting))
            meta.append({"breed":j,"coat":coat_id,"setting":setting})
images=np.stack(images)
np.save("/work/catprobes/all.npy",images)
for b in range(12): np.save(f"/work/catprobes/batch{b:02d}.npy",images[b*16:b*16+16])
json.dump(meta,open("/work/catprobes/meta.json","w"))
json.dump({
    "hound_cat_swaps":[2,7,0,3,4,5,6,1],
    "hound_cat_cycle":[2,7,1,3,4,5,6,0],
    "swaps_plus_setter_ragdoll":[2,7,0,3,6,5,4,1],
    "cycle_plus_setter_ragdoll":[2,7,1,3,6,5,4,0]
},open("/work/catprobes/fixed_hypotheses.json","w"))
print("Independent probes",images.shape,"range",images.min(),images.max())
