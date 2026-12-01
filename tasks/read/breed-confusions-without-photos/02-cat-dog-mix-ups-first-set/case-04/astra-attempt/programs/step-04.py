# WHY: Construct fixed, non-adaptively designed diagnostic images from breed appearance knowledge.
# No network is evaluated, and neither images nor candidates are fitted to network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import os, json
os.makedirs('/work/probes',exist_ok=True)
H=160
yy,xx=np.mgrid[:H,:H].astype(float)
xx=(xx+.5)/H; yy=(yy+.5)/H

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-50,50)))
def field(rng,sigma):
    z=gaussian_filter(rng.normal(size=(H,H)),sigma)
    return z/(z.std()+1e-9)

def render(j,k):
    rng=np.random.default_rng(43000+k) # matched nuisances across breeds
    style=k//16
    bgcols=np.array([[.37,.46,.24],[.62,.56,.46],[.37,.39,.43],
                     [.72,.70,.65],[.29,.40,.27],[.54,.41,.32]])
    bg=bgcols[k%len(bgcols)]
    low=field(rng,10); med=field(rng,3)
    im=np.clip(bg[None,None,:]+.07*low[...,None]+.018*med[...,None],0,1)
    im=np.broadcast_to(im,(H,H,3)).copy()
    im += (.06*(.5-yy))[...,None]
    # A softly defocused floor or garden plane.
    horizon=.65+rng.uniform(-.12,.12)
    im += sigmoid((yy-horizon)*25)[...,None]*np.array([.04,.015,-.015])
    if style==0: scale=rng.uniform(.24,.31); cy=.43
    elif style==1: scale=rng.uniform(.17,.22); cy=.32
    elif style==2: scale=rng.uniform(.32,.40); cy=.47
    elif style==3: scale=rng.uniform(.24,.33); cy=.40
    else: scale=rng.uniform(.20,.34); cy=.40
    cx=.5+rng.uniform(-.08,.08); cy+=rng.uniform(-.05,.05)
    angle=rng.uniform(-.16,.16)
    X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/scale
    Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/scale
    fine=field(rng,.7); grain=field(rng,2.5); fluff=field(rng,1.7)
    cat=j in [2,4,5,6]
    longfur=j in [2,4,5]
    tex=(.025 if not longfur else .045)*fine+.018*grain
    def paint(mask,col,shade=1,texture=True):
        nonlocal im
        color=np.asarray(col)
        if color.ndim==1: color=np.broadcast_to(color,(H,H,3))
        if np.ndim(shade)==2: shade=shade[...,None]
        c=color*shade
        if texture:c=c+tex[...,None]*(.35+.65*color)
        a=np.clip(mask,0,1)[...,None]
        im=im*(1-a)+np.clip(c,0,1)*a
    def ell(cx,cy,rx,ry,col,soft=.025,furry=False,light=True):
        u=(X-cx)/rx;v=(Y-cy)/ry
        r=np.sqrt(u*u+v*v)
        edge=r-(.025*fluff if furry else 0)
        m=sigmoid((1-edge)/soft)
        z=np.sqrt(np.maximum(0,1-np.minimum(r,1)**2))
        sh=.64+.26*z-.12*u-.08*v if light else np.ones_like(X)
        paint(m,col,np.clip(sh,.38,1.1))
        return m
    def tri(vertices,col,soft=.025):
        vs=np.array(vertices)
        signs=[]
        for a,b in zip(vs,np.roll(vs,-1,axis=0)):
            signs.append(((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/
                         (np.linalg.norm(b-a)+1e-9))
        signs=np.array(signs)
        if np.cross(vs[1]-vs[0],vs[2]-vs[0])<0: signs=-signs
        m=sigmoid(signs.min(0)/soft)
        paint(m,col,.87)
        return m
    def line(x1,y1,x2,y2,width,col,alpha=1):
        dx=x2-x1;dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy),0,1)
        d=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        paint(sigmoid((width-d)/.008)*alpha,col,texture=False)
    white=np.array([.90,.88,.82])
    brown=np.array([.27,.19,.14])
    gray=np.array([.39,.41,.43])
    tan=np.array([.65,.43,.25])
    point=brown if k%3 else np.array([.37,.37,.39])
    if j==0: coat=white.copy(); ear=np.array([.50,.36,.26]) if k%3 else white*.85
    elif j==1:
        coat=[gray,tan,np.array([.25,.22,.20]),white][k%4];ear=coat*.80
    elif j==3: coat=tan*(.90+.15*(k%3));ear=brown*.85
    elif j==7:
        coat=[np.array([.18,.17,.16]),gray,np.array([.43,.28,.19]),white*.85][k%4]
        ear=coat*.8
    elif j==4:
        coat=[white,np.array([.68,.68,.67]),np.array([.76,.55,.33]),
              np.array([.83,.77,.66])][k%4]
        ear=coat*.90
    else:
        coat=white if j==5 else np.array([.82,.77,.65])
        if j==6: coat=np.array([.79,.73,.60])
        ear=point*.83
    # Body, legs and chest.
    bodyw=1.02 if cat else 1.13
    if longfur: bodyw+=.12
    ell(.12,1.78,bodyw,1.43,coat,furry=longfur)
    for side in [-1,1]:
        ell(side*.48,2.38,.28 if cat else .33,.83,coat,furry=longfur)
        if j in [0,1,2,3,5,7]:
            ell(side*.48,2.92,.31,.32,white,furry=longfur)
    if cat:
        ell(0,1.15,.77,1.0,coat*1.04,furry=longfur)
    else:
        ell(0,1.7,.55,1.02,white*.95)
    # Ears behind the head.
    if cat:
        if j==4: ew,et=.79,-1.12
        elif j==6: ew,et=.94,-1.57
        else: ew,et=.87,-1.38
        for side in [-1,1]:
            v=[(side*.42,-.56),(side*(ew+.14),-.42),(side*ew,et)]
            tri(v,ear)
            tri([(side*.57,-.65),(side*(ew+.025),-.60),(side*ew,et+.20)],
                ear*.67+np.array([.075,.025,.025]))
    else:
        for side in [-1,1]:
            if j in [0,3] or k%3==0:
                ell(side*.87,-.23,.31,.75,ear)
                tri([(side*.66,-.75),(side*1.14,-.65),(side*1.02,.38)],ear*.85)
            else:
                tri([(side*.53,-.55),(side*1.03,-.30),(side*.87,-1.19)],ear)
                tri([(side*.58,-.66),(side*.94,-.62),(side*.81,-.25)],ear*.60)
    # Head silhouette.
    if j==4: rx,ry=1.0,.91
    elif j==6: rx,ry=.74,.89
    elif cat: rx,ry=.88,.88
    elif j==3: rx,ry=.84,1.01
    elif j==0: rx,ry=1.0,1.0
    else: rx,ry=.94,.90
    headcol=np.broadcast_to(coat,(H,H,3)).copy()
    if j in [2,5,6]:
        rad=np.sqrt((X/.83)**2+((Y-.05)/.89)**2)
        strength=.91 if j==6 else .85
        mask=strength*sigmoid((.92-rad)*7)
        headcol=headcol*(1-mask[...,None])+point*mask[...,None]
        # Ragdoll bicolor inverted V; some mitted or colorpoint variants.
        if j==5 and k%4!=0:
            blaze=sigmoid((.21+.61*(Y+.30)-np.abs(X))*25)*sigmoid((Y+.48)*22)
            headcol=headcol*(1-blaze[...,None])+white*blaze[...,None]
    if j==0:
        patch=np.exp(-((X-(.60 if k%2 else -.60))/.45)**4-((Y+.26)/.66)**4)
        if k%4!=0:headcol=headcol*(1-patch[...,None])+ear*patch[...,None]
    if j in [1,3,7]:
        if j==3:
            mask=sigmoid((Y-.05)*10)*np.exp(-(X/.77)**4)
            headcol=headcol*(1-mask[...,None])+np.array([.17,.135,.11])*mask[...,None]
        if k%3!=0:
            blaze=np.exp(-(X/(.11+.10*np.maximum(Y,0)))**4)*sigmoid((Y+.72)*20)
            headcol=headcol*(1-.9*blaze[...,None])+white*.9*blaze[...,None]
    ell(0,0,rx,ry,headcol,furry=longfur,soft=.025 if not longfur else .04)
    if longfur:
        for side in [-1,1]:
            ell(side*.53,.42,.45,.46,coat*.89,furry=True,soft=.045)
    # Eye sockets, eyelids, colored irises, pupils and highlights.
    eye_y=-.16 if cat else -.18
    eye_x=.37 if cat else .46
    eye_rx=.145 if cat else .112
    eye_ry=.10 if cat else .077
    for side in [-1,1]:
        ex=side*eye_x
        ell(ex,eye_y,eye_rx*1.35,eye_ry*1.4,headcol*.72,light=False)
        ell(ex,eye_y,eye_rx,eye_ry,np.array([.045,.038,.030]),light=False)
        iris=np.array([.30,.53,.65]) if j in [2,5,6] else (
             np.array([.68,.46,.17]) if j==4 else np.array([.30,.22,.12]))
        ell(ex,eye_y,eye_rx*.72,eye_ry*.81,iris,soft=.015,light=False)
        ell(ex,eye_y,.023 if cat else .042,eye_ry*.76,[.016,.017,.017],light=False)
        ell(ex-.025,eye_y-.028,.018,.018,[.91,.95,.97],soft=.008,light=False)
        if not cat:
            line(ex-.14,eye_y-.11,ex+.11,eye_y-.09,.026,coat*.48,.6)
    # Muzzle, nose and lips.
    if cat:
        muzzle=coat*.95 if j in [4,5] else point*.88
        for side in [-1,1]:
            ell(side*.145,.34,.25,.19,muzzle,soft=.035)
        nose_y=.27 if j==4 else .32
        tri([(-.09,nose_y),(.09,nose_y),(0,nose_y+.095)],
             [.29,.19,.18] if j in [4,5] else [.085,.066,.057],soft=.01)
        line(0,nose_y+.08,0,nose_y+.19,.012,[.14,.11,.10])
        line(0,nose_y+.19,-.12,nose_y+.225,.009,[.16,.13,.11])
        line(0,nose_y+.19,.12,nose_y+.225,.009,[.16,.13,.11])
        if style!=4:
            for side in [-1,1]:
                for t in range(3):
                    line(side*.17,.39+t*.045,side*(.77+.06*t),.36+t*.13,
                         .005,[.80,.78,.72],.55)
    else:
        muzz=white*.88 if j in [0,1] or k%3 else coat*.93
        if j==3:muzz=np.array([.22,.18,.15])
        if j==7 and k%3==0:muzz=coat*.92
        for side in [-1,1]:
            ell(side*.22,.47,.37,.36,muzz,soft=.028)
        ell(0,.35,.27,.16,[.065,.060,.055],soft=.018)
        for side in [-1,1]:
            ell(side*.15,.37,.066,.043,[.014,.013,.013],light=False)
        line(0,.46,0,.68,.019,[.065,.049,.040])
        line(0,.68,-.30,.72,.015,[.08,.06,.05])
        line(0,.68,.30,.72,.015,[.08,.06,.05])
        if k%5==0:
            ell(0,.82,.18,.18,[.46,.26,.25])
            line(0,.74,0,.90,.008,[.25,.13,.13])
    # Fixed photographic nuisances: exposure, color temperature, defocus, grain.
    im*=rng.uniform(.85,1.13)*np.array([rng.uniform(.97,1.04),1,rng.uniform(.95,1.04)])
    im=gaussian_filter(im,(rng.uniform(.15,.75),rng.uniform(.15,.75),0))
    im+=rng.normal(0,.006,im.shape)
    # Area-like downsampling, then standardization.
    im=zoom(np.clip(im,0,1),(64/H,64/H,1),order=1)
    return ((im-.5)/.25).transpose(2,0,1).astype(np.float32)

allx=[]; meta=[]
for k in range(80):
    for j in range(8):
        allx.append(render(j,k));meta.append((j,k,k//16))
allx=np.array(allx)
np.save('/work/probes/all.npy',allx)
np.save('/work/probes/meta.npy',np.array(meta))
for b in range(40):
    np.save(f'/work/probes/batch_{b:02d}.npy',allx[b*16:(b+1)*16])
print("Fixed bank:",allx.shape,"range",float(allx.min()),float(allx.max()))
print("40 batches, each containing two matched illustrations for every breed.")
print("No network evaluations performed.")
