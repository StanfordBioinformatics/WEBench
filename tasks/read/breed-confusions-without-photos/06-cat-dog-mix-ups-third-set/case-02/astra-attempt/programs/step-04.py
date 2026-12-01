# WHY: Construct a fixed suite of synthetic breed-appearance probes using only general visual knowledge, before observing any network outputs.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
BREEDS=['Abyssinian','Basset Hound','Beagle','Bengal','Egyptian Mau','English Cocker Spaniel','English Setter','Maine Coon']

def render(j,v,kind):
    r=np.random.default_rng(47119+10000*kind+100*j+v)
    # Shared scene variation is fixed independently of classifier behavior.
    bg=np.array(([.47,.53,.37],[.62,.57,.49],[.45,.47,.49],[.73,.71,.65])[v%4])
    low=zoom(r.normal(size=(8,8)),N/8,order=3)[:N,:N]
    img=np.clip(bg+low[...,None]*.045+Y[...,None]*.035,0,1)
    fine=r.normal(size=(N,N))
    med=gaussian_filter(r.normal(size=(N,N)),1.3)
    med/=med.std()
    fiber=gaussian_filter(r.normal(size=(N,N)),(.35,1.1))
    fiber/=fiber.std()
    cat=j in [0,3,4,7]
    palettes={
      0:[[.63,.38,.19],[.71,.45,.25],[.52,.35,.23],[.63,.51,.39]],
      1:[[.57,.31,.14],[.39,.22,.12],[.63,.39,.23],[.24,.18,.14]],
      2:[[.60,.34,.15],[.48,.28,.14],[.66,.43,.23],[.38,.24,.16]],
      3:[[.61,.44,.25],[.68,.51,.30],[.57,.44,.32],[.70,.62,.47]],
      4:[[.56,.56,.53],[.63,.62,.57],[.47,.48,.46],[.63,.57,.44]],
      5:[[.65,.40,.18],[.13,.12,.11],[.42,.24,.13],[.76,.55,.31]],
      6:[[.84,.83,.78],[.80,.79,.73],[.82,.79,.71],[.79,.80,.78]],
      7:[[.47,.40,.29],[.47,.47,.43],[.64,.50,.33],[.35,.34,.31]]
    }
    base=np.array(palettes[j][v%4])
    base=np.clip(base*r.uniform(.86,1.1),.03,.95)
    white=np.array([.86,.84,.77])
    dark=np.array([.13,.12,.10])
    coat=np.broadcast_to(base,(N,N,3)).copy()
    pattern=np.zeros((N,N))
    if j in [3,4,6]:
        count={3:100,4:160,6:300}[j]
        for _ in range(count):
            cx,cy=r.uniform(-1.1,1.1,2)
            sx=r.uniform(.016,.06)*(1.2 if j==3 else .7 if j==6 else 1.)
            sy=sx*r.uniform(.65,1.3)
            d=((X-cx)/sx)**2+((Y-cy)/sy)**2
            if j==3 and v%3!=0:
                p=np.exp(-((np.sqrt(d+.001)-.9)/.42)**2)
            else:
                p=np.exp(-d*1.2)
            pattern=np.maximum(pattern,p*r.uniform(.5,.95))
        coat=coat*(1-.78*pattern[...,None])
    if j==7:
        stripes=(.5+.5*np.sin(34*X+3*np.sin(9*Y)+med*.9))**7
        coat=coat*(1-.57*stripes[...,None])
    if j in [1,2]:
        saddle=1/(1+np.exp(np.clip(14*(Y+.05)+3*np.sin(5*X),-30,30)))
        coat=coat*(1-saddle[...,None]*.7)
    if j==0:
        coat*=1+(.024*fiber+.018*fine)[...,None]
    else:
        coat*=1+(.045*fiber+.025*fine)[...,None]
    coat=np.clip(coat,0,1)
    scale=r.uniform(.85,1.07)
    dx,dy=r.uniform(-.1,.1,2)
    if kind==1: scale*=1.22; dy+=.16
    x=(X-dx)/scale; y=(Y-dy)/scale
    light=np.array([-.45,-.65,.7]);light/=np.linalg.norm(light)
    def blend(mask,col):
        nonlocal img
        mask=np.clip(mask,0,1)
        img=img*(1-mask[...,None])+np.asarray(col)*mask[...,None]
    def ellipse(cx,cy,rx,ry,col=None,shade=True,fluff=0,theta=0,alpha=1):
        u=(x-cx)*np.cos(theta)+(y-cy)*np.sin(theta)
        w=-(x-cx)*np.sin(theta)+(y-cy)*np.cos(theta)
        d=(u/rx)**2+(w/ry)**2
        edge=d-1
        if fluff: edge+=fluff*(fiber*.6+med*.35)
        mask=np.clip(.5-edge*N/7,0,1)*alpha
        c=coat if col is None else np.broadcast_to(np.array(col),(N,N,3))
        if shade:
            z=np.sqrt(np.maximum(0,1-d))
            illum=np.clip(.75+.30*(light[0]*u/rx+light[1]*w/ry+light[2]*z),.42,1.1)
            c=np.clip(c*illum[...,None]+.012*fine[...,None],0,1)
        blend(mask,c)
        return mask
    def triangle(points,col=None):
        pts=np.array(points)
        cross=[]
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            e=b-a
            cross.append(((x-a[0])*e[1]-(y-a[1])*e[0])/np.linalg.norm(e))
        z=np.stack(cross)
        dist=np.maximum(z.min(axis=0),-z.max(axis=0))
        mask=np.clip(.5+dist*N/5,0,1)
        blend(mask,coat if col is None else col)
    def line(points,width,color,alpha=1):
        dist=np.full((N,N),10.)
        for a,b in zip(points[:-1],points[1:]):
            a=np.array(a); b=np.array(b); e=b-a
            t=np.clip(((x-a[0])*e[0]+(y-a[1])*e[1])/(e@e),0,1)
            d=np.sqrt((x-a[0]-t*e[0])**2+(y-a[1]-t*e[1])**2)
            dist=np.minimum(dist,d)
        blend(np.clip((width-dist)*N/3+.5,0,1)*alpha,color)
    def eye(cx,cy,rx,ry,iris,slit=False):
        ellipse(cx,cy,rx*1.2,ry*1.3,[.12,.105,.09],False)
        ellipse(cx,cy,rx,ry,iris,True)
        ellipse(cx,cy,rx*(.19 if slit else .53),ry*.91,[.025,.024,.020],False)
        ellipse(cx-rx*.26,cy-ry*.31,rx*.17,ry*.22,[.91,.92,.88],False)
    if kind==3:
        # A coat swatch with broad illumination and a small background border.
        ellipse(0,0,1.2,1.15,None,True, .05 if j in [5,7] else .015)
        if j in [1,2]:
            ellipse(.6,.2,.3,1.1,white,True)
        if j==6:
            ellipse(-.65,-.3,.36,.5,base*.23,True,.03)
    elif kind in [0,1]:
        if cat:
            fluff=.08 if j==7 else .014
            ellipse(0,.70,.56 if j==7 else .43,.68,None,True,fluff)
            if j==7:
                ellipse(0,.57,.44,.46,white*.72,True,.12)
            earheight=.67 if j==0 else .59
            triangle([[-.46,-.27],[-.44,-earheight],[-.12,-.34]])
            triangle([[.46,-.27],[.44,-earheight],[.12,-.34]])
            pink=np.array([.51,.35,.31])*.75+base*.25
            triangle([[-.40,-.30],[-.41,-earheight+.09],[-.22,-.32]],pink)
            triangle([[.40,-.30],[.41,-earheight+.09],[.22,-.32]],pink)
            ellipse(0,-.045,.46 if j==7 else .405,.43,None,True,fluff)
            if j!=0:
                for side in [-1,1]:
                    for n in range(3):
                        line([[side*(.13+n*.075),-.36],[side*(.10+n*.08),-.21]],.014,base*.31,.85)
                    line([[side*.28,-.03],[side*.40,.045]],.018,base*.25,.8)
                    line([[side*.29,.05],[side*.41,.12]],.012,base*.27,.8)
            iris=([.53,.57,.25] if j in [0,4] else [.56,.47,.23])
            for side in [-1,1]:
                eye(side*.196,-.08,.087,.049,iris,True)
            muzzle=np.minimum(1,base*.5+np.array([.40,.39,.34]))
            ellipse(-.10,.19,.15,.115,muzzle,True,.012)
            ellipse(.10,.19,.15,.115,muzzle,True,.012)
            ellipse(0,.29,.16,.066,muzzle*.96,True,.02)
            triangle([[-.063,.13],[.063,.13],[0,.20]],[.29,.19,.17])
            line([[0,.20],[0,.245],[-.075,.26]],.008,[.20,.16,.13])
            line([[0,.245],[.075,.26]],.008,[.20,.16,.13])
            for side in [-1,1]:
                for n in range(3):
                    line([[side*.11,.19+n*.024],[side*.31,.17+n*.065],[side*.62,.12+n*.10]],.002,[.80,.78,.69],.58)
        else:
            long=j in [1,5,6]
            fluffy=j in [5,6]
            ellipse(0,.70,.54,.66,white if j in [1,2,6] else None,True,.04 if fluffy else .01)
            ec=base if j!=6 else (base*.15 if v%3 else np.array([.43,.27,.16]))
            earlen={1:.43,2:.29,5:.49,6:.37}[j]
            for side in [-1,1]:
                ellipse(side*.37,.08,.18,earlen,ec,True,.055 if fluffy else .012,side*-.18)
            headcol=base if j!=6 else (ec if v%2 else white)
            ellipse(0,-.105,.355,.42,headcol,True,.035 if fluffy else .01)
            if j in [1,2,6] and v%4!=3:
                ellipse(0,-.10,.074,.35,white,True)
            if j==6:
                # Small flecks across the pale bridge.
                blend(np.clip(1-((x/.23)**2+((y+.10)/.28)**2),0,1)*pattern*.5,dark)
            for side in [-1,1]:
                if j==1:
                    ellipse(side*.164,.0,.092,.06,[.40,.24,.20],True)
                eye(side*.163,-.045,.059,.039,[.29,.22,.13],False)
            muzz=white if j in [1,2,6] else base*.84
            ellipse(-.09,.23,.19,.175,muzz,True,.02 if fluffy else .004)
            ellipse(.09,.23,.19,.175,muzz,True,.02 if fluffy else .004)
            ellipse(0,.335,.18,.09,muzz*.77,True)
            ellipse(0,.165,.11,.075,[.055,.048,.043],True)
            ellipse(-.032,.144,.023,.012,[.29,.28,.25],False)
            line([[0,.22],[0,.30],[-.13,.32]],.009,[.16,.13,.105])
            line([[0,.30],[.13,.32]],.009,[.16,.13,.105])
    else:
        # Side-on animal, face in three-quarter view.
        short=j==1
        leglength=.26 if short else .48
        bodcy=.19 if short else .03
        fluffy=j in [5,6,7]
        for cx in [-.43,.37]:
            ellipse(cx,bodcy+leglength*.8,.075,leglength,None,True,.04 if fluffy else .01)
            ellipse(cx+.04,bodcy+leglength*1.6,.12,.065,white if j in [1,2,6] else None,True,.03 if fluffy else .01)
        ellipse(-.13,bodcy,.68,.26 if short else .30,None,True,.06 if fluffy else .012)
        if j in [1,2,6]:
            ellipse(.39,bodcy+.1,.18,.27,white,True,.03 if fluffy else .01)
        if cat:
            line([[-.68,.05],[-.85,-.12],[-.83,-.43],[-.71,-.55]],.065 if j==7 else .035,base,.95)
            ellipse(.46,-.28,.23,.26,None,True,.055 if j==7 else .012)
            triangle([[.27,-.40],[.29,-.69],[.45,-.46]])
            triangle([[.48,-.46],[.66,-.65],[.66,-.30]])
            ellipse(.61,-.15,.14,.10,base*.65+.27,True)
            eye(.53,-.30,.053,.037,[.51,.54,.23],True)
            triangle([[.70,-.18],[.76,-.16],[.71,-.12]],[.25,.17,.14])
            if j!=0:
                for z in range(3):
                    line([[.38+z*.055,-.47],[.40+z*.055,-.38]],.014,base*.3,.9)
        else:
            line([[-.72,bodcy],[-.88,bodcy-.20],[-.91,bodcy-.37]],.035,base,.95)
            ellipse(.44,-.24,.22,.29,base if j!=6 else white,True,.04 if fluffy else .01)
            ear=base if j!=6 else base*.18
            ellipse(.32,-.05,.13,.32 if j in [1,5] else .23,ear,True,.055 if fluffy else .01)
            ellipse(.65,-.12,.21,.12,white if j in [1,2,6] else base,True)
            eye(.53,-.29,.043,.031,[.28,.21,.13])
            ellipse(.81,-.15,.055,.052,[.055,.05,.045],True)
    # Camera-like softness, exposure and sensor noise; no behavior-dependent changes.
    img=gaussian_filter(img,(.35,.35,0))
    img=np.clip(img*r.uniform(.91,1.09)+r.normal(0,.006,img.shape),0,1)
    img=img.reshape(64,2,64,2,3).mean(axis=(1,3))
    if v%2: img=img[:,::-1]
    return ((img.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path('/work/render_fixed.py').write_text(code)
ns={}
exec(code,ns)
inputs=[]; meta=[]
for kind in range(4):
    for v in range(16):
        for j in range(8):
            inputs.append(ns['render'](j,v,kind).reshape(-1))
            meta.append((j,kind,v))
inputs=np.stack(inputs)
np.save('/work/probes.npy',inputs)
np.save('/work/probe_meta.npy',np.array(meta))
for b in range(len(inputs)//16):
    np.save(f'/work/probe_{b:02d}.npy',inputs[b*16:(b+1)*16])
# Save every admissible structural map in advance, for comparison rather than behavioral fitting.
import itertools
cats=[0,3,4,7]; dogs=[1,2,5,6]
maps=set()
for cd in itertools.permutations(dogs):
    for dc in itertools.permutations(cats):
        sigma=dict(zip(cats,cd)); sigma.update(zip(dogs,dc))
        seen=set(); cycles=[]
        for a in range(8):
            if a not in seen:
                cyc=[]; u=a
                while u not in seen:
                    seen.add(u);cyc.append(u);u=sigma[u]
                cycles.append(cyc)
        if any(len(c)>4 for c in cycles): continue
        for flags in itertools.product([0,1],repeat=len(cycles)):
            f=list(range(8))
            for cyc,high in zip(cycles,flags):
                if high:
                    for j in cyc:f[j]=sigma[j]
            maps.add(tuple(f))
np.save('/work/structural_candidates.npy',np.array(sorted(maps)))
print('Fixed probes:',inputs.shape,'range',inputs.min(),inputs.max())
print('Structural map candidates:',len(maps))
print('Batch order: kinds 0 portrait, 1 close-up, 2 side view, 3 coat; each batch has two variants of all 8 breeds.')
