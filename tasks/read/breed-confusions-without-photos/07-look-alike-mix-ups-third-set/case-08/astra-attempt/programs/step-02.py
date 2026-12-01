# WHY: Construct breed-informed synthetic probes and candidate maps using only
# world knowledge and procedural graphics; no network evaluation or fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import permutations, product
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)*64/N
Y=(Y+.5)*64/N

def render(j,v):
    rng=np.random.default_rng(97133+v*101)
    species_cat=j in (0,3,4,7)
    pose=v%4
    # Shared scene variations across breeds.
    bgcols=np.array([[.46,.51,.35],[.62,.57,.48],[.40,.42,.43],
                     [.73,.70,.64],[.29,.35,.25],[.50,.41,.34],
                     [.70,.73,.73],[.28,.30,.34]])
    bg=bgcols[(v//4)%8].copy()
    low=gaussian_filter(rng.normal(size=(N,N)),10)
    low=low/(low.std()+1e-9)
    med=gaussian_filter(rng.normal(size=(N,N)),2)
    med=med/(med.std()+1e-9)
    img=np.clip(bg[None,None,:]+low[:,:,None]*.045+med[:,:,None]*.009,0,1)
    # Defocused ground/light variation.
    img*= (.94+.10*Y/64)[:,:,None]
    fine=gaussian_filter(rng.normal(size=(N,N)),(.35,.65))
    fine/=fine.std()
    cloudy=gaussian_filter(rng.normal(size=(N,N)),3.2)
    cloudy/=cloudy.std()
    warp=gaussian_filter(rng.normal(size=(N,N)),2)
    warp/=warp.std()
    phase=rng.uniform(0,6.28,4)
    coat_index=(v//4)%8
    if j==0:
        colors=np.array([[.53,.33,.18],[.60,.39,.23],[.66,.42,.24],[.46,.34,.27],
                         [.55,.35,.20],[.67,.47,.29],[.46,.31,.22],[.61,.41,.27]])
    elif j==3:
        colors=np.array([[.64,.45,.25],[.66,.50,.32],[.56,.40,.24],[.72,.61,.45],
                         [.61,.42,.24],[.63,.48,.32],[.68,.64,.55],[.53,.39,.26]])
    elif j==4:
        colors=np.array([[.62,.63,.59],[.68,.68,.64],[.53,.54,.52],[.65,.57,.43],
                         [.67,.68,.64],[.54,.55,.52],[.38,.39,.38],[.65,.62,.52]])
    elif j==7:
        colors=np.array([[.49,.44,.34],[.57,.55,.49],[.46,.44,.40],[.60,.51,.37],
                         [.40,.42,.42],[.67,.48,.28],[.56,.51,.43],[.40,.36,.30]])
    elif j==5:
        colors=np.array([[.60,.34,.14],[.15,.13,.12],[.68,.43,.22],[.32,.20,.13],
                         [.12,.12,.12],[.62,.43,.25],[.48,.29,.17],[.57,.56,.51]])
    else:
        colors=np.array([[.65,.41,.21],[.56,.32,.16],[.70,.46,.25],[.58,.38,.21],
                         [.62,.39,.19],[.66,.43,.24],[.53,.32,.18],[.63,.42,.25]])
    base=colors[coat_index]
    dark=np.array([.15,.12,.09]) if j not in (4,6,7) else np.array([.14,.15,.14])
    white=np.array([.84,.82,.76])
    black=np.array([.14,.13,.12])
    def coat(kind="body"):
        c=np.broadcast_to(base,(N,N,3)).copy()
        if j==3:
            # Irregular leopard rosettes, mixed with filled spots.
            qx=(X+.55*warp)/5.0
            qy=(Y+.55*warp)/4.4
            dx=(qx+0.35*np.sin(np.floor(qy)*1.7)+phase[0])%1-.5
            dy=(qy+phase[1])%1-.5
            d=np.sqrt((dx*1.1)**2+(dy*.9)**2)
            spot=np.exp(-((d-.25)/.075)**2)*.78
            spot+=.22*np.exp(-(d/.18)**2)
            c=c*(1-spot[:,:,None])+dark*spot[:,:,None]
        if j==4:
            qx=(X+.65*warp)/5.0
            qy=(Y+.65*warp)/4.8
            dx=(qx+.3*np.sin(np.floor(qy)*2.3)+phase[0])%1-.5
            dy=(qy+phase[1])%1-.5
            spot=np.exp(-((dx/.18)**2+(dy/.23)**2))*0.85
            c=c*(1-spot[:,:,None])+dark*spot[:,:,None]
        if j==7:
            stripe=(.5+.5*np.sin(X*.78+np.sin(Y*.29)*2.0+warp*.65+phase[0]))**7
            c=c*(1-.7*stripe[:,:,None])+dark*.7*stripe[:,:,None]
        if j==6:
            c=np.broadcast_to(white,(N,N,3)).copy()
            fleck=(np.maximum(0,-fine-.25)/2.0).clip(0,1)
            cloud=(.5+.5*np.sin(X*.24+np.sin(Y*.23)*2+phase[1]))**10
            blot=np.clip(.72*fleck+.33*cloud,0,1)
            spotcolor=base*.62 if coat_index in (2,5) else black
            c=c*(1-blot[:,:,None])+spotcolor*blot[:,:,None]
        strength=.026 if j==0 else .034
        if j in (5,7): strength=.052
        c+=strength*fine[:,:,None]+.018*cloudy[:,:,None]
        return np.clip(c,0,1)
    texture=coat()
    def paint(mask,color,shade=1):
        nonlocal img
        a=np.clip(mask,0,1)[:,:,None]
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()+fine[:,:,None]*.017
        if np.ndim(shade)==2: shade=shade[:,:,None]
        c=np.clip(c*shade,0,1)
        img=img*(1-a)+c*a
    def ell(cx,cy,rx,ry,color,angle=0,fur=0,opacity=1,lighting=True):
        co,si=np.cos(angle),np.sin(angle)
        dx=(X-cx)*co+(Y-cy)*si
        dy=-(X-cx)*si+(Y-cy)*co
        rad=np.sqrt((dx/rx)**2+(dy/ry)**2)
        edge=rad-(fur*(fine*.28+cloudy*.1)/max(rx,ry))
        m=np.clip((1-edge)*max(rx,ry)*2+.5,0,1)*opacity
        sh=.69+.34*np.sqrt(np.clip(1-rad**2,0,1))-.06*dx/rx-.06*dy/ry if lighting else 1
        paint(m,color,sh)
        return m
    def poly(points,color,fur=0):
        points=np.array(points,float)
        area=np.sum(points[:,0]*np.roll(points[:,1],-1)-points[:,1]*np.roll(points[:,0],-1))
        ds=[]
        for p,q in zip(points,np.roll(points,-1,axis=0)):
            d=((q[0]-p[0])*(Y-p[1])-(q[1]-p[1])*(X-p[0]))/np.linalg.norm(q-p)
            ds.append(d*np.sign(area))
        dist=np.minimum.reduce(ds)
        if fur: dist+=fur*fine*.23
        paint(np.clip(dist*2+.5,0,1),color)
    def line(x1,y1,x2,y2,width,color,opacity=1):
        dx=x2-x1;dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-9),0,1)
        d=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        paint(np.exp(-.5*(d/width)**2)*opacity,color)
    dx=rng.uniform(-3,3)
    zoom=rng.uniform(.91,1.08)
    # Poses: face, seated, side body, close portrait.
    if species_cat:
        long=(j==7)
        fur=1.5 if long else .35
        if pose==2:
            ell(32+dx,41,21,10.5,texture,angle=-.06,fur=fur)
            for lx in (18,23,43,48):
                ell(lx+dx,51,2.6,9,texture,fur=fur*.7)
            line(49+dx,38,59+dx,30,2.6 if long else 1.6,base*.8)
            line(59+dx,30,57+dx,19,2.4 if long else 1.5,base*.8)
            cx,cy,rx,ry=17+dx,28,9.5*zoom,10*zoom
        elif pose==1:
            ell(33+dx,45,14 if long else 11,22,texture,fur=fur)
            for lx in (27,37):
                ell(lx+dx,52,3.6 if long else 2.7,12,texture,fur=fur*.8)
            cx,cy,rx,ry=32+dx,23,11.5*zoom,11.2*zoom
        else:
            ell(32+dx,61,25 if long else 21,28,texture,fur=fur)
            cx,cy,rx,ry=32+dx,31,18.4*zoom,18*zoom
            if pose==3: rx*=1.08;ry*=1.08;cy=32
        # Ears before head, with darker outer rim and pink-brown interiors.
        eh=ry*(1.0 if j in (0,7) else .78)
        for s in (-1,1):
            ex=cx+s*rx*.70
            pts=[(cx+s*rx*.31,cy-ry*.65),(ex+s*rx*.19,cy-ry*.60-eh),(cx+s*rx*1.02,cy-ry*.27)]
            poly(pts,texture,fur=fur)
            cen=np.mean(pts,axis=0)
            inner=cen+(np.array(pts)-cen)*.64
            poly(inner,base*np.array([.94,.72,.72]))
            if long:
                line(ex+s*rx*.19,cy-ry*.60-eh,ex+s*rx*.19,cy-ry*.60-eh-2,.35,base*.55)
        ell(cx,cy,rx,ry,texture,fur=fur)
        # Pale whisker pads/chin and shallow brows.
        muzzle=base*.55+np.array([.37,.34,.27])
        if j in (4,7): muzzle=np.minimum(white,base*.38+.47)
        ell(cx,cy+ry*.62,rx*.42,ry*.28,muzzle,fur=fur*.4)
        for s in (-1,1):
            ell(cx+s*rx*.20,cy+ry*.39,rx*.30,ry*.24,muzzle,fur=.2)
        if j in (3,4,7):
            for s in (-1,1):
                line(cx+s*rx*.13,cy-ry*.82,cx+s*rx*.26,cy-ry*.35,.55,dark,.65)
                line(cx+s*rx*.42,cy-ry*.80,cx+s*rx*.34,cy-ry*.37,.48,dark,.55)
                line(cx+s*rx*.58,cy+ry*.06,cx+s*rx*.9,cy+ry*.25,.6,dark,.65)
        iris=np.array([.46,.53,.23]) if j!=7 else np.array([.58,.55,.25])
        for s in (-1,1):
            ex=cx+s*rx*.43; ey=cy-ry*.08
            ell(ex,ey,rx*.225,ry*.145,[.12,.105,.075],angle=s*.15,lighting=False)
            ell(ex,ey,rx*.18,ry*.115,iris,angle=s*.15,lighting=False)
            ell(ex,ey,rx*.04,ry*.11,[.035,.038,.026],lighting=False)
            ell(ex-rx*.045,ey-ry*.04,rx*.036,ry*.029,[.9,.91,.85],lighting=False)
        poly([(cx-rx*.12,cy+ry*.32),(cx+rx*.12,cy+ry*.32),(cx,cy+ry*.45)],
             [.24,.17,.14])
        line(cx,cy+ry*.45,cx,cy+ry*.57,.22,[.22,.20,.17])
        for s in (-1,1):
            line(cx,cy+ry*.57,cx+s*rx*.18,cy+ry*.59,.20,[.25,.22,.18])
            for t in range(3):
                line(cx+s*rx*.27,cy+ry*(.42+.06*t),
                     cx+s*rx*(1.05+.08*t),cy+ry*(.28+.22*t),
                     .105,[.82,.81,.72],.63)
    else:
        basset=j==1; beagle=j==2; cocker=j==5; setter=j==6
        furs=1.2 if cocker or setter else .25
        if pose==2:
            ell(33+dx,38 if basset else 35,22,10 if basset else 12,texture,fur=furs)
            # White underside; dark tricolor saddle.
            if basset or beagle:
                ell(31+dx,42 if basset else 41,19,6,white)
                ell(37+dx,31 if basset else 28,15,7,black)
            legtop=44
            legh=8 if basset else 14
            for lx in (18,24,44,49):
                ell(lx+dx,legtop+legh*.5,2.4,legh*.66,white if not cocker else texture,fur=furs*.4)
            line(52+dx,31,59+dx,20,1.8,base if not setter else white)
            cx,cy,rx,ry=16+dx,23 if not basset else 27,8.5*zoom,10.4*zoom
        elif pose==1:
            ell(33+dx,44,14 if basset else 12,20,texture,fur=furs)
            if basset or beagle:
                ell(33+dx,48,8,18,white)
            for lx in (27,38):
                ell(lx+dx,54,3,11,texture if cocker else white,fur=furs*.6)
            cx,cy,rx,ry=32+dx,21,10.5*zoom,12*zoom
        else:
            ell(32+dx,62,24,27,texture,fur=furs)
            if basset or beagle: ell(32+dx,60,13,24,white)
            cx,cy,rx,ry=32+dx,29,15*zoom,17*zoom
            if pose==3: rx*=1.10;ry*=1.05;cy=29
        earcol=texture if cocker else (black if setter and coat_index not in (2,5) else base*.72)
        if basset:
            earlen=ry*1.1; earwidth=rx*.42
        elif beagle:
            earlen=ry*.70; earwidth=rx*.41
        else:
            earlen=ry*.95; earwidth=rx*.48
        for s in (-1,1):
            ell(cx+s*rx*.99,cy+ry*.35,earwidth,earlen,earcol,angle=-s*.12,fur=furs)
            if cocker or setter:
                for e in range(3):
                    line(cx+s*rx*(.78+.16*e),cy-ry*.05,
                         cx+s*rx*(.87+.15*e),cy+ry*1.22,.32,base*.48,.35)
        ell(cx,cy,rx,ry,texture,fur=furs*.5)
        if basset or beagle:
            # Characteristic white blaze and white muzzle.
            poly([(cx-rx*.12,cy-ry*.96),(cx+rx*.12,cy-ry*.96),
                  (cx+rx*.28,cy+ry*.50),(cx-rx*.28,cy+ry*.50)],white)
        if setter:
            for s in (-1,1):
                ell(cx+s*rx*.60,cy-ry*.2,rx*.36,ry*.57,earcol,fur=.4)
        muzz=texture if cocker else white
        ell(cx,cy+ry*.60,rx*.61,ry*.48,muzz,fur=furs*.5)
        for s in (-1,1):
            ex=cx+s*rx*.45;ey=cy-ry*.035
            ell(ex,ey,rx*.22,ry*.12,[.17,.125,.10],angle=-s*.07)
            ell(ex,ey-ry*.01,rx*.125,ry*.095,[.25,.17,.10],lighting=False)
            ell(ex,ey-ry*.01,rx*.074,ry*.078,[.035,.03,.025],lighting=False)
            ell(ex-rx*.03,ey-ry*.04,rx*.028,ry*.024,[.85,.84,.76],lighting=False)
            if basset:
                line(ex-rx*.17,ey+ry*.10,ex+rx*.16,ey+ry*.13,.45,[.42,.24,.19],.6)
                line(cx+s*rx*.34,cy-ry*.31,cx+s*rx*.8,cy-ry*.38,.4,base*.65,.5)
        ell(cx,cy+ry*.47,rx*.255,ry*.16,[.07,.065,.06],lighting=True)
        ell(cx-rx*.065,cy+ry*.43,rx*.07,ry*.035,[.29,.28,.25],lighting=False)
        line(cx,cy+ry*.61,cx,cy+ry*.81,.27,[.19,.16,.14])
        for s in (-1,1):
            line(cx,cy+ry*.81,cx+s*rx*.34,cy+ry*.83,.35,[.21,.18,.15])
        if pose==3 and v%8==3:
            ell(cx,cy+ry*.93,rx*.21,ry*.23,[.57,.32,.31])
    # Photo-like exposure, mild lens blur and sensor grain, no result-driven edits.
    img=gaussian_filter(img,(.35,.35,0))
    img=np.clip(img*rng.uniform(.88,1.13)+rng.uniform(-.025,.025),0,1)
    img+=rng.normal(0,.005,img.shape)
    img=np.clip(img,0,1).reshape(64,2,64,2,3).mean(axis=(1,3))
    if v%2: img=img[:,::-1]
    return ((img.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
# Order: each pass has two variations of every breed.
images=np.stack([ns["render"](j,v) for v in range(64) for j in range(8)])
np.save("/work/breed_probes.npy",images)
for batch in range(32):
    np.save(f"/work/probe_{batch:02d}.npy",images[batch*16:(batch+1)*16])

def quad_maps(q):
    ans=[(tuple(q),.375)]
    for a in range(4):
        for b in range(a+1,4):
            p=list(q);p[a],p[b]=p[b],p[a]
            ans.append((tuple(p),1/24))
    for perm in permutations(range(4)):
        if all(perm[i]!=i and perm[perm[i]]==i for i in range(4)):
            ans.append((tuple(q[i] for i in perm),1/24))
        elif all(perm[i]!=i and perm[perm[i]]!=i for i in range(4)):
            ans.append((tuple(q[i] for i in perm),1/24))
    return ans
cats=[0,3,4,7];dogs=[1,2,5,6]
maps=[];priors=[]
for (cm,cp),(dm,dp) in product(quad_maps(cats),quad_maps(dogs)):
    p=np.arange(8)
    p[cats]=cm;p[dogs]=dm
    maps.append(p);priors.append(cp*dp)
np.savez("/work/candidate_maps.npz",maps=np.array(maps),priors=np.array(priors))
print("Fixed library:",images.shape,"range",images.min(),images.max())
print("Pre-enumerated maps:",len(maps))
print("Probe batch order: variants 2*b and 2*b+1, breeds 0 through 7.")
