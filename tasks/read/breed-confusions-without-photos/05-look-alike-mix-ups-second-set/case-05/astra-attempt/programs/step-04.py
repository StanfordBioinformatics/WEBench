# WHY: Render predefined breed-appearance probes without evaluating or fitting any network.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
from pathlib import Path
N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N

def render(breed, seed, full=False):
    r=np.random.default_rng(seed)
    noise=[gaussian_filter(r.normal(size=(N,N)),s) for s in [.45,1.1,2.4,5,12]]
    noise=[v/(v.std()+1e-9) for v in noise]
    bg=np.array(r.choice([[.48,.39,.31],[.68,.65,.61],[.29,.31,.34],[.73,.62,.50],
                         [.81,.80,.76],[.31,.40,.21],[.43,.48,.28],[.37,.42,.44]]))
    im=np.clip(bg+(.045*noise[4]+.025*noise[3])[...,None],0,1)
    cx=.5+r.uniform(-.055,.055); cy=(.39 if full else .45)+r.uniform(-.025,.02)
    s=r.uniform(.90,1.08)*(.73 if full else 1)
    light=r.uniform(-.65,-.15)
    if breed==0:
        coat=np.array([.88,.84,.74])+r.normal(0,.025,3)
        point=np.array(r.choice([[.27,.20,.16],[.36,.34,.34],[.39,.29,.22]]))
        rx,ry,fur,ear,eye=.228*s,.235*s,.010*s,.15*s,.039*s
    elif breed==5:
        coat=np.array([.91,.89,.83])+r.normal(0,.025,3)
        point=np.array(r.choice([[.34,.28,.25],[.43,.44,.45],[.26,.21,.19]]))
        rx,ry,fur,ear,eye=.243*s,.24*s,.012*s,.14*s,.038*s
    elif breed==6:
        coat=np.array([.78,.72,.60])+r.normal(0,.03,3)
        point=np.array(r.choice([[.20,.14,.10],[.30,.25,.22],[.32,.33,.34]]))
        rx,ry,fur,ear,eye=.192*s,.225*s,.002*s,.20*s,.036*s
    elif breed==3:
        coat=np.array(r.choice([[.88,.87,.82],[.79,.75,.65],[.56,.57,.58],
                               [.80,.55,.32],[.30,.29,.28],[.69,.64,.56]]))
        point=coat*.83
        rx,ry,fur,ear,eye=.253*s,.233*s,.018*s,.10*s,.048*s
    elif breed==1:
        coat=np.array(r.choice([[.72,.52,.32],[.81,.65,.43],[.88,.82,.68],
                               [.62,.40,.23],[.32,.23,.18],[.80,.68,.51]]))
        point=coat*.62
        rx,ry,fur,ear,eye=.206*s,.214*s,.002*s,.25*s,.047*s
    elif breed==2:
        coat=np.array([.91,.89,.83])
        point=np.array([.13,.12,.12] if r.random()<.8 else [.48,.25,.12])
        rx,ry,fur,ear,eye=.241*s,.21*s,.013*s,.18*s,.052*s
    elif breed==4:
        coat=np.array(r.choice([[.80,.49,.22],[.86,.61,.32],[.75,.43,.18],
                               [.88,.79,.59],[.87,.66,.41],[.31,.27,.24]]))
        point=coat*.64
        rx,ry,fur,ear,eye=.235*s,.225*s,.024*s,.12*s,.031*s
    else:
        coat=np.array(r.choice([[.64,.43,.24],[.74,.55,.32],[.70,.51,.30],[.56,.39,.24]]))
        point=np.array([.21,.22,.23])
        rx,ry,fur,ear,eye=.213*s,.224*s,.017*s,.16*s,.033*s
    coat=np.clip(coat,0,1)
    bicolor=breed==5 and r.random()<.68
    blacktan=breed==1 and r.random()<.18
    tabby=breed==3 and r.random()<.24

    def comp(col,alpha):
        nonlocal im
        im=im*(1-alpha[...,None])+np.clip(col,0,1)*alpha[...,None]
    def blob(x,y,wx,wy,col,fluff=0,angle=0,texture=1,field=None):
        dx=X-x; dy=Y-y
        u=(np.cos(angle)*dx+np.sin(angle)*dy)/wx
        v=(-np.sin(angle)*dx+np.cos(angle)*dy)/wy
        q=np.sqrt(u*u+v*v+1e-10); th=np.arctan2(v,u)
        edge=(.30*noise[0]+.45*noise[1]+.4*np.sin(th*39+noise[2]))*fluff/min(wx,wy)
        alpha=np.clip((1-q+edge)*N*min(wx,wy)*1.25+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(q,1)**2))
        sh=.69+.27*z+light*.14*u-.09*v
        tex=texture*(.025*noise[0]+.028*noise[1]+.018*noise[2])
        base=np.asarray(col) if field is None else field
        comp(base*sh[...,None]+tex[...,None],alpha)
    def triangle(pts,col,soft=.005):
        a,b,c=np.asarray(pts)
        det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/det
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/det
        alpha=np.clip(np.minimum(np.minimum(u,v),1-u-v)/soft+.5,0,1)
        comp(np.asarray(col)*(.93+.07*noise[2])[...,None]+.015*noise[0][...,None],alpha)
    def line(x0,y0,x1,y1,col,width,opacity=1):
        dx=x1-x0; dy=y1-y0
        t=np.clip(((X-x0)*dx+(Y-y0)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x0-t*dx)**2+(Y-y0-t*dy)**2)
        comp(np.array(col),np.clip((width-d)*N+.5,0,1)*opacity)

    im*=1-.20*np.exp(-((X-cx)/(.30*s))**2-((Y-(.88 if full else .98))/.07)**2)[...,None]
    body=point if breed==7 else coat
    bodyfield=np.broadcast_to(body,im.shape).copy()
    if breed==2: bodyfield[(X<cx-.015*s)&(Y<.80)]=point
    if full:
        blob(cx+.19*s,.77,.14*s,.18,body*.83,fur,angle=-.4)
        blob(cx,.67,.23*s,.25,body,fur,field=bodyfield)
        for sign in [-1,1]:
            pc=np.array([.91,.89,.83]) if breed in [0,2,5] else coat
            blob(cx+sign*.11*s,.86,.072*s,.065,pc,fur*.4)
            if breed==6: blob(cx+sign*.11*s,.87,.06*s,.035,point,.001)
    else:
        blob(cx,.87,.31*s,.38*s,body,fur*1.2,field=bodyfield)
    if breed in [0,5,2]: blob(cx,cy+.26*s,.22*s,.21*s,coat*1.025,fur*1.4)
    if breed==4: blob(cx,cy+.17*s,.31*s,.29*s,coat*1.08,fur*1.3)
    if breed==7: blob(cx,cy+.20*s,.22*s,.22*s,coat*.9,fur*1.3)
    for sign in [-1,1]:
        if breed==2:
            blob(cx+sign*.23*s,cy+.005*s,.105*s,.235*s,point,fur*1.2,angle=sign*.17)
        else:
            pts=[(cx+sign*rx*.22,cy-ry*.65),
                 (cx+sign*rx*(1.02 if breed in [1,6] else .74),cy-ry*.70-ear),
                 (cx+sign*rx*1.03,cy-ry*.31)]
            ec=point if breed in [0,5,6] else coat*.85
            triangle(pts,ec,.016)
            inn=np.array(pts)*.69+np.mean(pts,axis=0)*.31
            inner=ec*.7 if breed in [0,5,6] else ec*.65+np.array([.19,.11,.12])
            triangle(inn,inner,.026)
    u=(X-cx)/rx; v=(Y-cy)/ry
    field=np.broadcast_to(coat,im.shape).copy()
    if breed in [0,5,6]:
        mask=np.clip((np.exp(-((u/.92)**4+(v/.93)**4))-.12)/.73,0,1)
        if breed==6: mask=np.maximum(mask,.16*np.exp(-v*v))
        field=field*(1-mask[...,None])+point*mask[...,None]
        if bicolor:
            half=.07+.52*np.clip((v+.64)/1.48,0,1)
            white=np.clip((half-np.abs(u))/.09+.5,0,1)*np.clip((v+.75)/.16,0,1)
            field=field*(1-white[...,None])+coat*white[...,None]
    elif breed==2:
        side=np.clip((np.abs(u)-(.18+.11*np.maximum(v,0)))/.10+.5,0,1)
        field=field*(1-side[...,None])+point*side[...,None]
    elif breed==7:
        field*=1-(.19*np.exp(-((u/.50)**2+((v+.55)/.55)**2)))[...,None]
        field+=(.045*np.sin(45*u+7*np.abs(v)+2*noise[2]))[...,None]
    elif blacktan:
        black=np.clip((-v+.35)/.25,0,1)
        field=field*(1-black[...,None])+np.array([.16,.13,.11])*black[...,None]
    elif tabby:
        field*=1-(np.maximum(0,np.cos(17*u+4*v+noise[2]))*.19*np.clip(.7-v,0,1))[...,None]
    blob(cx,cy,rx,ry,coat,fur,field=field)
    if breed in [0,3,4,5,7]:
        for sign in [-1,1]:
            cheek=coat if breed in [3,4,7] else point*.55+coat*.45
            if bicolor: cheek=coat*.96
            blob(cx+sign*.12*s,cy+.10*s,.12*s,.14*s,cheek,fur*.7)
    nose_y=cy+(.076 if breed in [2,3] else .112)*s
    mc=coat*.88
    if breed in [0,6]: mc=point*1.3
    if breed==5: mc=coat if bicolor else point*1.25
    if breed==1: mc=coat*1.10
    if breed==2: mc=coat
    for sign in [-1,1]: blob(cx+sign*.038*s,nose_y+.025*s,.068*s,.047*s,mc,fur*.15,texture=.5)
    ec=np.array([.29,.53,.68]) if breed in [0,5,6] else np.array([.39,.24,.10])
    if breed==3: ec=np.array([.65,.43,.12])
    for sign in [-1,1]:
        ex=cx+sign*(.101 if breed in [1,2,3] else .093)*s
        ey=cy+(.005 if breed not in [3,2] else -.005)*s+r.uniform(-.003,.003)
        cat=breed in [0,3,5,6]; eh=eye*(.67 if cat and breed!=3 else .90)
        blob(ex,ey,eye*1.16,eh*1.20,[.10,.075,.06],.0008,texture=.1)
        blob(ex,ey,eye,eh,[.72,.69,.65] if breed==2 else ec*.55,0,texture=.1)
        blob(ex-sign*.002*s,ey,eye*.75,eh*.90,ec,0,texture=.15)
        blob(ex,ey,(.18 if cat and breed!=3 else .49)*eye,eh*.80,[.018,.021,.023],0,texture=0)
        blob(ex-eye*.23,ey-eh*.30,eye*.20,eye*.17,[.91,.93,.94],0,texture=0)
        line(ex-eye*.85,ey-eh*.62,ex+eye*.82,ey-eh*.66,[.12,.10,.09],.002*s,.8)
        if blacktan: blob(ex,ey-.055*s,.037*s,.016*s,coat,.001,texture=.3)
    dog=breed not in [0,3,5,6]
    nw=(.040 if dog else .030)*s; nh=(.024 if dog else .019)*s
    nc=np.array([.075,.064,.058]) if dog or breed in [0,5,6] else np.array([.43,.26,.25])
    if dog:
        blob(cx,nose_y,nw,nh,nc,0,texture=.1)
        for sign in [-1,1]: blob(cx+sign*nw*.55,nose_y+nh*.04,nw*.23,nh*.25,[.015,.014,.013],0,texture=0)
    else:
        triangle([(cx-nw,nose_y-nh*.40),(cx+nw,nose_y-nh*.40),(cx,nose_y+nh)],nc,.035)
    blob(cx-nw*.19,nose_y-nh*.30,nw*.33,nh*.14,nc+.19,0,texture=0)
    line(cx,nose_y+nh*.55,cx,nose_y+.041*s,[.13,.10,.09],.0015*s,.8)
    for sign in [-1,1]:
        line(cx,nose_y+.041*s,cx+sign*.043*s,nose_y+.034*s,[.17,.12,.10],.0012*s,.7)
        for k in range(3):
            blob(cx+sign*(.039+.015*k)*s,nose_y+(.018+.010*(k%2))*s,.002*s,.002*s,mc*.45,0,texture=0)
        if breed in [0,3,5,6,7]:
            for k in range(4):
                yy=nose_y+(.016+k*.011)*s
                line(cx+sign*.062*s,yy,cx+sign*r.uniform(.23,.31)*s,
                     yy+(k-1.5)*.026*s,[.78,.77,.72],.00075*s,.55)
    if breed in [0,2,3,4,5,7]:
        for k in range(160):
            th=r.uniform(0,2*np.pi); rr=r.uniform(.58,1.05)
            xx=cx+rx*rr*np.cos(th); yy=cy+ry*rr*np.sin(th)
            if abs(xx-cx)<.14*s and abs(yy-cy)<.15*s: continue
            length=r.uniform(.012,.043)*s*(1.5 if breed in [4,7] else 1)
            ang=1.57+np.sign(xx-cx)*r.uniform(-.38,.38) if breed==7 else th+r.normal(0,.2)
            line(xx,yy,xx+length*np.cos(ang),yy+length*np.sin(ang),
                 coat+r.uniform(-.11,.09),.0008*s,.34)
    im=rotate(np.clip(im,0,1),r.uniform(-9,9),axes=(0,1),reshape=False,order=1,mode="nearest")
    im*=r.uniform(.88,1.08)*np.array([1.03,1,.95])
    im+=r.normal(0,.008,im.shape)
    im=gaussian_filter(im,sigma=(r.uniform(.25,.65),r.uniform(.25,.65),0))
    return np.clip(zoom(im,(64/N,64/N,1),order=1),0,1)

meta=[]
for batch in range(32):
    images=[]
    for j in range(8):
        for rep in range(2):
            k=2*batch+rep
            full=k%4==3
            im=render(j,104729*j+7919*k+17041,full)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((batch,len(images)-1,j,k,int(full)))
    np.save(f"/work/portraits_{batch:02d}.npy",np.stack(images))
np.save("/work/portrait_metadata.npy",np.asarray(meta))
print("Created 32 fixed batches of 16 portraits (64 per breed).")
print("Range:",np.load("/work/portraits_00.npy").min(),np.load("/work/portraits_00.npy").max())
