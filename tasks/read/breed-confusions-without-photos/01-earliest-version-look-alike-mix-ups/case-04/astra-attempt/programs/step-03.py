# WHY: Construct a fixed, independently specified bank of synthetic visual probes;
# no network is evaluated and no parameters depend on network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
P=Path("/work")
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
X=(xx+.5)/N; Y=(yy+.5)/N

def rgb(v): return np.array(v,dtype=float)/255
def smoothstep(x): return np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
def tri(a,b,c):
    den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
    u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
    v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den
    return smoothstep(np.minimum(np.minimum(u,v),1-u-v)*35+.3)
def line_mask(points,width):
    dist=np.full((N,N),100.)
    for a,b in zip(points[:-1],points[1:]):
        a=np.array(a); b=np.array(b); d=b-a
        t=np.clip(((X-a[0])*d[0]+(Y-a[1])*d[1])/(d@d+1e-12),0,1)
        dist=np.minimum(dist,np.hypot(X-a[0]-t*d[0],Y-a[1]-t*d[1]))
    return np.clip((width-dist)*N+.5,0,1)

def render(j,k):
    r=np.random.default_rng(41000+k*137)  # paired nuisance variation across breeds
    cat=j in [2,4,5,6]
    # Background and illumination independent of breed.
    bgpal=[(105,123,76),(158,145,123),(115,113,110),(168,170,166),
           (117,94,75),(82,107,74),(186,169,148),(145,148,158)]
    bg=rgb(bgpal[k%len(bgpal)])
    coarse=gaussian_filter(r.normal(size=(N,N)),r.uniform(3,10))
    coarse=coarse/(coarse.std()+1e-8)
    fine=gaussian_filter(r.normal(size=(N,N)),.7)
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im*=np.clip(1+.10*coarse[...,None]+.035*fine[...,None]+.13*(.5-Y[...,None]),.55,1.5)
    light=r.uniform(-.35,.35)
    long=j in [2,4,5]
    # Head-and-shoulder and wider seated compositions, fixed before any outputs.
    wide=(k%6==5)
    scale=r.uniform(.86,1.08)*(0.70 if wide else 1)
    cx=.5+r.uniform(-.07,.07); cy=(.39 if wide else .43)+r.uniform(-.035,.035)
    rx=(.225 if cat else .235)*scale
    ry=(.225 if cat else .24)*scale
    if j==4: rx*=1.09; ry*=.98
    if j==6: rx*=.82; ry*=1.02
    if j==0: rx*=1.10; ry*=.96
    if j==3: rx*=.94; ry*=1.08
    if j==7: rx*=1.02; ry*=.92
    if j==1: rx*=1.02
    view=r.uniform(-.18,.18)
    facecx=cx+view*rx
    texraw=r.normal(size=(N,N))
    tex=gaussian_filter(texraw, (.45,1.1) if long else (.35,.35))
    tex/=tex.std()+1e-8
    rough=gaussian_filter(r.normal(size=(N,N)),1.0)
    rough/=rough.std()+1e-8
    # Breed-specific coat distributions from general knowledge.
    point=rgb([(62,47,40),(73,65,59),(91,83,78),(49,43,39)][k%4])
    pale=rgb([(226,216,197),(214,204,187),(233,224,209),(209,203,196)][k%4])
    white=rgb((237,231,219))
    style=0
    if j in [2,5,6]:
        coat=pale.copy()
        if j==6: coat=coat-rgb((8,11,14))
        if j==5: style=[1,1,1,0,0,2,1,2][k%8]  # bicolor, point, mitted
    elif j==4:
        coat=rgb([(230,226,213),(170,169,165),(205,164,112),(222,216,202),
                  (112,113,112),(205,191,169),(238,232,216),(157,135,108)][k%8])
    elif j==0:
        coat=white.copy()
    elif j==1:
        coat=rgb([(165,135,104),(130,133,133),(217,209,191),(99,77,59),
                  (182,148,110),(115,117,117),(228,220,203),(132,107,86)][k%8])
    elif j==3:
        coat=rgb([(165,113,70),(178,124,75),(133,92,60),(182,134,85),
                  (152,104,66),(109,84,65),(192,139,90),(148,107,71)][k%8])
    else:
        coat=rgb([(47,46,44),(88,94,99),(75,64,55),(48,46,44),
                  (109,111,111),(123,89,61),(57,53,50),(78,77,76)][k%8])
    texamp=.035 if long else .018
    def paint(mask,col,shade=1,texture=0):
        nonlocal im
        col=np.asarray(col)
        layer=col*np.asarray(shade)[...,None] if np.ndim(shade)==2 else col*shade
        if texture: layer=layer+texture*tex[...,None]
        im=im*(1-mask[...,None])+np.clip(layer,0,1)*mask[...,None]
    def ell(ex,ey,erx,ery,col,texture=0,shaded=True,fur=0):
        dx=(X-ex)/erx; dy=(Y-ey)/ery
        q=dx*dx+dy*dy
        qm=q-(fur*rough if fur else 0)
        m=smoothstep((1-qm)*N*min(erx,ery)/2+.5)
        z=np.sqrt(np.maximum(1-q,0))
        sh=np.clip(.62+.36*z-.15*dy+light*dx,.35,1.15) if shaded else 1
        paint(m,col,sh,texture)
        return m
    # Torso and paws.
    by=cy+ry*1.50
    brx=rx*(1.20 if long else .98)
    bry=ry*(2.05 if wide else 1.90)
    ell(cx,by,brx,bry,coat,texamp,fur=.055 if long else .012)
    chest=ell(cx+view*rx*.3,by+ry*.28,brx*.53,bry*.65,
              white if j in [0,1,3,7,5] else coat,texamp,
              fur=.05 if long else .008)
    if wide:
        for side in [-1,1]:
            pc=white if j in [0,2,5] or (not cat and k%3) else coat
            ell(cx+side*rx*.65,.89+r.uniform(-.015,.015),rx*.39,ry*.32,pc,texamp)
    # Ears, behind head.
    if cat:
        eh=ry*(1.18 if j==6 else (.61 if j==4 else .84))
        for s in [-1,1]:
            a=(cx+s*rx*.91,cy-ry*.37)
            b=(cx+s*rx*.64,cy-ry*.74-eh)
            c=(cx+s*rx*.18,cy-ry*.64)
            m=tri(a,b,c)
            earcol=point if j in [2,5,6] else coat*.78
            paint(m,earcol,.90,texamp)
            mid=np.array([a,b,c]).mean(0)
            aa=mid+.62*(np.array(a)-mid)
            bb=mid+.80*(np.array(b)-mid)
            cc=mid+.62*(np.array(c)-mid)
            paint(tri(aa,bb,cc),rgb((126,100,95)) if j==4 else earcol*.73,1,.012)
    else:
        for s in [-1,1]:
            ec=coat*.66
            if j==0: ec=rgb((107,81,62)) if (k+s)%3 else white*.8
            if j==3:
                pts=[(cx+s*rx*.55,cy-ry*.79),(cx+s*rx*1.12,cy-ry*.63),
                     (cx+s*rx*.94,cy+ry*.17)]
            elif k%5==0:
                pts=[(cx+s*rx*.5,cy-ry*.72),(cx+s*rx*.85,cy-ry*1.35),
                     (cx+s*rx*1.02,cy-ry*.20)]
            else:
                pts=[(cx+s*rx*.58,cy-ry*.78),(cx+s*rx*1.19,cy-ry*.56),
                     (cx+s*rx*1.03,cy-ry*.03)]
            paint(tri(*pts),ec,1,texamp)
            paint(line_mask([pts[0],pts[2]],.006),ec*.55)
    # Face ellipsoid and coat patterns.
    dx=(X-cx)/rx; dy=(Y-cy)/ry
    q=dx*dx+dy*dy
    face=smoothstep((1-q+(.05 if long else .01)*rough)*N*rx/2+.5)
    albedo=np.broadcast_to(coat,(N,N,3)).copy()
    if j in [2,5,6]:
        # Seal/blue points taper naturally into lighter cheek fur.
        mx=(X-facecx)/(rx*(.86 if j!=6 else .91))
        my=(Y-(cy+ry*.13))/(ry*(.85 if j!=6 else .92))
        pm=smoothstep((1-mx*mx-my*my)*3+.15)
        albedo=albedo*(1-pm[...,None])+point*pm[...,None]
        if j==5 and style==1:
            vwidth=.11+np.maximum((Y-(cy-ry*.45))/ry,0)*.62
            v=smoothstep((vwidth-np.abs((X-facecx)/rx))*20)
            albedo=albedo*(1-v[...,None])+white*v[...,None]
        if j==5 and style==2:
            m=np.exp(-(((X-facecx)/(rx*.65))**2+((Y-cy-ry*.56)/(ry*.30))**2)*1.3)
            albedo=albedo*(1-m[...,None])+white*m[...,None]
    elif j==0:
        s=1 if k%2 else -1
        patch=np.exp(-(((X-(cx+s*rx*.60))/(rx*.55))**2+((Y-cy+ry*.22)/(ry*.70))**2)*1.3)
        if k%5!=0:
            patch=smoothstep((patch-.26)*5)
            pc=rgb((112,82,58)) if k%3 else rgb((51,48,43))
            albedo=albedo*(1-patch[...,None])+pc*patch[...,None]
    elif j in [1,3,7]:
        if j==3:
            m=np.exp(-(((X-facecx)/(rx*.70))**2+((Y-cy-ry*.44)/(ry*.59))**2)*1.1)
            m=smoothstep(m*1.4)
            albedo=albedo*(1-m[...,None])+rgb((43,37,32))*m[...,None]
        if (j==1 and k%3!=0) or (j==3 and k%3==0) or (j==7 and k%5==0):
            width=(.14 if j!=1 else .25)*(1+1.4*np.maximum(dy,0))
            blaze=smoothstep((width-np.abs((X-facecx)/rx))*20)
            albedo=albedo*(1-blaze[...,None])+white*blaze[...,None]
        if k%8 in [3,5] and j!=0:
            brindle=(np.sin(22*dx+5*dy+coarse)*.5+.5)**6*.27
            albedo*=1-brindle[...,None]
    if j==4 and k%8 in [2,5,7]:
        stripes=(np.sin(17*dx+4*np.sin(dy*3)+coarse)*.5+.5)**6*.15
        albedo*=1-stripes[...,None]
    z=np.sqrt(np.maximum(1-q,0))
    shade=np.clip(.62+.40*z-.13*dy+light*dx,.40,1.15)
    paint(face,albedo,shade,texamp)
    # Cheeks / muzzle, giving three-dimensional rounded volumes.
    if cat:
        muzzlecol=white*.90 if (j==5 and style in [1,2]) else (coat*.96 if j==4 else point*1.15)
        my=cy+ry*(.30 if j==4 else .41)
        for s in [-1,1]:
            ell(facecx+s*rx*.20,my,rx*(.27 if j==4 else .30),ry*.25,muzzlecol,.012)
        nosey=cy+ry*(.18 if j==4 else .37)
    else:
        my=cy+ry*.43
        muzzlecol=rgb((49,43,38)) if j==3 else (white*.91 if j==0 or (j==1 and k%3) else coat*.90)
        for s in [-1,1]:
            ell(facecx+s*rx*.26,my,rx*.39,ry*(.37 if j==3 else .33),muzzlecol,.008)
        nosey=cy+ry*.35
    # Eye sockets, irises, pupils and tiny highlights.
    ey=cy-ry*(.08 if j==4 else .18)
    sep=rx*(.45 if cat else .49)
    for s in [-1,1]:
        ex=facecx+s*sep
        ew=rx*(.225 if cat else .175)
        eh=ry*(.18 if j==4 else (.15 if cat else .115))
        ell(ex,ey,ew*1.20,eh*1.27,rgb((43,39,34)),0,False)
        iris=rgb((92,143,177)) if j in [2,5,6] else (rgb((174,143,65)) if cat else rgb((100,76,45)))
        ell(ex,ey,ew,eh,iris,0,True)
        ell(ex-view*rx*.12,ey,ew*(.28 if cat else .48),eh*.88,rgb((12,14,14)),0,False)
        ell(ex-ew*.25,ey-eh*.30,ew*.17,eh*.18,rgb((225,228,223)),0,False)
        brow=line_mask([(ex-ew,ey-eh*.85),(ex,ey-eh*1.12),(ex+ew,ey-eh*.75)],.004)
        paint(brow,rgb((45,40,36)))
    # Nose, mouth and whisker follicles.
    if cat:
        nc=rgb((123,85,77)) if j==4 or (j==5 and style==1) else rgb((49,39,38))
        nosepts=[(facecx-rx*.12,nosey-ry*.045),(facecx+rx*.12,nosey-ry*.045),
                 (facecx,nosey+ry*.095)]
        paint(tri(*nosepts),nc)
        paint(line_mask([(facecx,nosey+ry*.07),(facecx,nosey+ry*.20),
                         (facecx-rx*.18,nosey+ry*.25)],.004),nc*.65)
        paint(line_mask([(facecx,nosey+ry*.20),(facecx+rx*.18,nosey+ry*.25)],.004),nc*.65)
        for s in [-1,1]:
            for t in range(3):
                pts=[(facecx+s*rx*.20,nosey+ry*(.14+.08*t)),
                     (facecx+s*rx*.68,nosey+ry*(.12+.12*t)),
                     (facecx+s*rx*(1.08+.08*t),nosey+ry*(.0+.20*t))]
                paint(line_mask(pts,.0016),white*.85)
    else:
        ell(facecx,nosey,rx*.245,ry*.155,rgb((34,31,29)),.009)
        for s in [-1,1]:
            ell(facecx+s*rx*.13,nosey+ry*.035,rx*.075,ry*.050,rgb((15,14,13)),0,False)
        ell(facecx-rx*.04,nosey-ry*.05,rx*.10,ry*.025,rgb((108,103,94)),0,False)
        paint(line_mask([(facecx,nosey+ry*.13),(facecx,nosey+ry*.37),
                         (facecx-rx*.35,nosey+ry*.40)],.006),rgb((39,31,27)))
        paint(line_mask([(facecx,nosey+ry*.37),(facecx+rx*.35,nosey+ry*.40)],.006),rgb((39,31,27)))
        if k%4==0:
            ell(facecx,cy+ry*.82,rx*.20,ry*.28,rgb((165,106,108)),.005)
        if j in [0,3]:
            for s in [-1,1]:
                paint(line_mask([(facecx+s*rx*.11,cy-ry*.63),
                                 (facecx+s*rx*.20,cy-ry*.40),
                                 (facecx+s*rx*.17,cy-ry*.27)],.0035),coat*.65)
    # Camera-like blur, lighting and sensor noise, fixed distributions.
    im=gaussian_filter(im,(r.uniform(.35,.9),r.uniform(.35,.9),0))
    im*=r.uniform(.83,1.12)
    im=np.clip(im+r.normal(0,.007,size=im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

# 96 fixed images per breed; consecutive execution batches each have two per breed.
allx=[]; ids=[]
for k in range(96):
    for j in range(8):
        allx.append(render(j,k)); ids.append((j,k))
allx=np.stack(allx); ids=np.array(ids)
np.save(P/"probe_bank.npy",allx)
np.save(P/"probe_ids.npy",ids)
for b in range(48):
    np.save(P/f"probes_{b:02d}.npy",allx[16*b:16*(b+1)])
print("Saved",allx.shape,"in 48 batches; no network evaluated.")
print("Probe mean RGB by breed")
for j in range(8):
    q=allx[ids[:,0]==j]
    print(j,np.round((q.mean((0,2,3))*.25+.5)*255,1))
