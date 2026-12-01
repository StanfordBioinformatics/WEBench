# WHY: Predeclare candidate maps and construct breed-informed probe images without using network behavior.
import numpy as np, itertools, json
from pathlib import Path
from scipy.ndimage import gaussian_filter
root=Path("/work")
quads=[[0,1,3,4],[2,5,6,7]]
def quad_maps(q):
    maps={tuple(q)}
    for p in itertools.permutations(q):
        if any(a==b for a,b in zip(q,p)): continue
        nxt=dict(zip(q,p)); cycles=[]; seen=set()
        for a in q:
            if a not in seen:
                cyc=[]; b=a
                while b not in seen:
                    seen.add(b); cyc.append(b); b=nxt[b]
                cycles.append(cyc)
        for flags in itertools.product([False,True],repeat=len(cycles)):
            d=dict(zip(q,q))
            for cyc,high in zip(cycles,flags):
                if high:
                    for a in cyc: d[a]=nxt[a]
            maps.add(tuple(d[a] for a in q))
    return sorted(maps)
qm=[quad_maps(q) for q in quads]
maps=[]
for a,b in itertools.product(*qm):
    m=np.arange(8)
    m[quads[0]]=a; m[quads[1]]=b; maps.append(m)
maps=np.array(maps)
np.save("/work/candidate_maps.npy",maps)
np.save("/work/candidate_scores.npy",np.eye(8,dtype=np.float64)[maps])
print("Frozen candidates:",len(maps),"; quad candidates:",list(map(len,qm)))

script = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=128
Y,X=np.mgrid[0:N,0:N]/(N-1)
def render(j,k):
    rng=np.random.default_rng(81931+1009*k)
    # Shared nuisance variables across breeds.
    xx=(X-.5)/rng.uniform(.88,1.12)+.5+rng.uniform(-.065,.065)
    yy=(Y-.5)/rng.uniform(.91,1.12)+.5+rng.uniform(-.05,.05)
    if k%2: xx=1-xx
    noise=gaussian_filter(rng.normal(size=(N,N)),.6)
    noise=noise/(noise.std()+1e-9)
    coarse=gaussian_filter(rng.normal(size=(N,N)),5)
    coarse=coarse/(coarse.std()+1e-9)
    fur=gaussian_filter(rng.normal(size=(N,N)),(.5,1.1))
    fur=fur/(fur.std()+1e-9)
    edgenoise=gaussian_filter(rng.normal(size=(N,N)),.75)
    # Blurred naturalistic background: green outdoors or neutral domestic interior.
    if k%4==0:
        base=np.array([.29,.37,.20]); bgtex=np.array([.12,.15,.08])
    elif k%4==1:
        base=np.array([.48,.41,.34]); bgtex=np.array([.11,.10,.08])
    elif k%4==2:
        base=np.array([.68,.66,.61]); bgtex=np.array([.09,.09,.10])
    else:
        base=np.array([.23,.29,.30]); bgtex=np.array([.09,.10,.11])
    im=np.clip(base+coarse[:,:,None]*bgtex,0,1)
    im += .025*np.sin(yy[:,:,None]*18+rng.uniform(0,6))*np.ones(3)
    def ellipse(cx,cy,rx,ry,ang=0):
        dx=xx-cx;dy=yy-cy;c=np.cos(ang);s=np.sin(ang)
        u=c*dx+s*dy;v=-s*dx+c*dy
        return 1-(u/rx)**2-(v/ry)**2
    def poly(verts):
        # Convex polygon, vertices clockwise or counterclockwise.
        val=[]
        for (a,b),(c,d) in zip(verts,verts[1:]+verts[:1]):
            cross=(c-a)*(yy-b)-(d-b)*(xx-a)
            val.append(cross/(np.hypot(c-a,d-b)+1e-9))
        st=np.stack(val)
        return np.maximum(np.min(st,axis=0),np.min(-st,axis=0))*12
    def coat(col,amount=.06):
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3)).copy()
        lighting=.93+.12*(.6-xx)-.08*(yy-.4)+.02*coarse
        return col*lighting[:,:,None]+amount*(.70*fur+.30*noise)[:,:,None]
    def paint(d,col,texture=.04,edge=.02,relief=.08):
        nonlocal im
        a=np.clip(.5+(d+edge*edgenoise)/.065,0,1)
        c=coat(col,texture)
        c+=relief*np.clip(d,0,1)[:,:,None]
        im=im*(1-a[:,:,None])+np.clip(c,0,1)*a[:,:,None]
    def eye(cx,cy,rx,ry,iris,tilt=0):
        paint(ellipse(cx,cy,rx*1.16,ry*1.32,tilt),[.09,.065,.05],.008,.002,.02)
        paint(ellipse(cx,cy,rx,ry,tilt),iris,.01,.001,.06)
        paint(ellipse(cx+.001,cy,.0045 if j in [2,5,6,7] else rx*.52,ry*.85),[.025,.03,.03],.003,0,0)
        paint(ellipse(cx-rx*.27,cy-ry*.26,rx*.19,ry*.2),[.92,.95,.96],0,0,0)
    white=np.array([.84,.82,.76])
    cream=np.array([.76,.69,.54])
    brown=np.array([.33,.21,.13])
    dark=np.array([.12,.095,.075])
    if j in [2,5,6,7]:
        longhair=j!=7
        portrait=k%4!=3
        cy=.43 if portrait else .35
        rx={2:.205,5:.235,6:.22,7:.185}[j]
        ry={2:.225,5:.205,6:.23,7:.215}[j]
        fluffy=.085 if longhair else .018
        bodycol=white.copy() if j in [2,6] else cream.copy()
        point=dark.copy()
        if k%8 in [2,3]: point=np.array([.28,.28,.285])
        if k%8==4: point=np.array([.30,.23,.17])
        if j==5:
            palettes=[[.83,.81,.75],[.58,.59,.59],[.72,.52,.30],[.80,.75,.64],
                      [.23,.24,.25],[.64,.59,.50],[.91,.89,.83],[.48,.43,.36]]
            bodycol=np.array(palettes[k%8])
        # Broad furred body and forelegs.
        by=cy+.37
        btex=.065 if longhair else .035
        paint(ellipse(.50,by,.26 if longhair else .20,.33),bodycol,btex,fluffy,.11)
        if not portrait:
            for lx in [.415,.585]:
                paint(ellipse(lx,.80,.067 if longhair else .047,.19),bodycol,btex,fluffy,.06)
                pawcol=white if j in [2,6] else (point if j==7 else bodycol)
                paint(ellipse(lx,.93,.072,.045),pawcol,.045,fluffy,.06)
        # Ears behind face.
        earheight=.21 if j==7 else .16
        for s in [-1,1]:
            ex=.5+s*rx*.76
            verts=[(ex-s*.075,cy-.10),(ex+s*.075,cy-.095),(ex+s*.025,cy-earheight-.13)]
            paint(poly(verts),point if j!=5 else bodycol,btex,fluffy,.08)
            verts2=[(ex-s*.035,cy-.12),(ex+s*.037,cy-.12),(ex+s*.02,cy-earheight-.07)]
            paint(poly(verts2),point*.75+np.array([.12,.055,.05]),.025,fluffy*.3,.02)
        # Head pattern: seal/blue points, ragdoll white inverted V, solid Persian.
        head=np.broadcast_to(bodycol,(N,N,3)).copy()
        if j!=5:
            mask=ellipse(.5,cy+.015,rx*.85,ry*.84)
            m=np.clip(mask*2+.15,0,1)
            head=head*(1-m[:,:,None])+point*m[:,:,None]
            if j==6 and k%4!=0:
                width=np.clip((yy-(cy-.145))*1.0,.0,.22)
                v=np.clip((width-np.abs(xx-.5))*65+.5,0,1)
                head=head*(1-v[:,:,None])+white*v[:,:,None]
        elif k%8 in [5,7]:
            # Faint tabby markings.
            bands=(np.sin((xx-.5)*100+np.sin(yy*25)*1.2)>.65)*(yy<cy+.04)
            head-=bands[:,:,None]*.12
        paint(ellipse(.5,cy,rx,ry),head,btex,fluffy,.12)
        # Cheek ruff, prominent in long-haired breeds.
        if longhair:
            for s in [-1,1]:
                cc=bodycol if j==5 else (white if j==6 and k%4!=0 else point*.65+bodycol*.35)
                paint(ellipse(.5+s*rx*.54,cy+.10,rx*.56,.115,-s*.15),cc,.065,fluffy,.07)
        ey=cy-.016 if j!=5 else cy-.005
        ex=rx*.44
        iris=[.28,.51,.65] if j!=5 else [.63,.44,.13]
        for s in [-1,1]:
            eye(.5+s*ex,ey,.036 if j!=7 else .033,.019,iris,s*.13)
        # Muzzle and nose.
        my=cy+.09 if j!=5 else cy+.062
        mc=bodycol if j==5 else (white if j==6 and k%4!=0 else point*.82+np.array([.045,.035,.03]))
        for s in [-1,1]:
            paint(ellipse(.5+s*.033,my+.025,.050 if j!=5 else .057,.039),mc,.03,fluffy*.5,.05)
        nose=[.46,.24,.25] if (j==5 or (j==6 and k%4!=0)) else [.10,.065,.06]
        paint(poly([(.479,my),(.521,my),(.5,my+.024)]),nose,.01,.001,.02)
        paint(ellipse(.5,my+.031,.003,.013),[.16,.12,.11],0,0,0)
        # A few subtle whiskers, rather than graphic outlines.
        for s in [-1,1]:
            for t in [-1,0,1]:
                line=my+.032+t*.013+s*(xx-(.5+s*.045))*(.13*t)
                a=np.exp(-((yy-line)/.0015)**2)*((xx-.5)*s>.045)*((xx-.5)*s<.235)
                im=im*(1-.25*a[:,:,None])+np.array([.79,.77,.72])*.25*a[:,:,None]
    else:
        # Dog portraits with coat patterns fixed by breed knowledge.
        portrait=k%4!=3
        cy=.40 if portrait else .33
        rx={0:.185,1:.185,3:.19,4:.17}[j]
        ry={0:.235,1:.215,3:.225,4:.23}[j]
        tan=np.array([.53,.31,.14])
        black=np.array([.105,.09,.075])
        if k%8 in [2,6]: tan=np.array([.36,.25,.17])
        if j==3:
            colors=[[.60,.37,.16],[.16,.12,.095],[.66,.43,.19],[.33,.19,.095],
                    [.13,.13,.13],[.59,.37,.18],[.53,.30,.12],[.33,.22,.15]]
            tan=np.array(colors[k%8])
        if j==4 and k%3==1: black=np.array([.39,.25,.13])
        longhair=j in [3,4]
        tex=.07 if longhair else .04
        edge=.06 if longhair else .018
        body=np.broadcast_to(white,(N,N,3)).copy()
        if j in [0,1]:
            saddle=(xx<.62)&(yy<cy+.46)&(yy>cy+.23)
            body[saddle]=black
            side=(xx>.65)&(yy>cy+.25)
            body[side]=tan
        elif j==3:
            body[:]=tan
            if k%8==7: body[np.abs(xx-.5)<.09]=white
        else:
            speck=(gaussian_filter(rng.normal(size=(N,N)),.9))
            tick=speck>np.quantile(speck,.78)
            body[tick]=black
        paint(ellipse(.52,cy+.40,.28,.31,.13),body,tex,edge,.10)
        if not portrait:
            for lx in [.41,.61]:
                paint(ellipse(lx,.81,.066,.18),white if j!=3 else tan,tex,edge,.05)
                paint(ellipse(lx,.94,.082,.043),white if j!=3 else tan,tex,edge,.05)
        # Drooping ears are longer for basset and spaniel.
        ery={0:.265,1:.16,3:.235,4:.19}[j]
        erx={0:.087,1:.081,3:.102,4:.068}[j]
        for s in [-1,1]:
            earcol=tan if j in [0,1,3] else black
            fold=.05*np.sin(yy*70+xx*14)
            ec=np.broadcast_to(earcol,(N,N,3)).copy()+fold[:,:,None]
            paint(ellipse(.5+s*rx*1.02,cy+.09,erx,ery,s*-.12),ec,tex,edge,.07)
        head=np.broadcast_to(tan if j in [0,1,3] else white,(N,N,3)).copy()
        if j in [0,1]:
            # Dark upper eye patches and a white central blaze.
            for s in [-1,1]:
                patch=ellipse(.5+s*.11,cy-.10,.095,.12)>0
                if k%3!=1: head[patch]=tan*.48+black*.52
            width=.025 if j==0 else .035
            width=width+.06*np.maximum(0,(yy-cy)/.18)
            blaze=(np.abs(xx-.5)<width)&(yy>cy-.22)
            head[blaze]=white
        elif j==4:
            tick=gaussian_filter(rng.normal(size=(N,N)),.75)
            head[tick>np.quantile(tick,.87)]=black*.7+white*.3
            if k%4!=2:
                patch=ellipse(.5+(-1 if k%2 else 1)*.10,cy-.06,.085,.14)>0
                head[patch]=black
        elif k%8==7:
            head[np.abs(xx-.5)<.035]=white
        paint(ellipse(.5,cy,rx,ry),head,tex,edge*.6,.11)
        # Eye sockets and amber/brown eyes.
        ey=cy-.035
        for s in [-1,1]:
            if j==0:
                paint(ellipse(.5+s*.087,ey+.016,.043,.022),[.39,.22,.19],.014,.002,.02)
            eye(.5+s*.087,ey,.030,.018,[.28,.18,.09],s*.08)
            paint(ellipse(.5+s*.088,ey-.036,.039,.018),
                  tan*.9 if j!=4 else white*.85,.035,edge*.5,.03)
        # Long pale muzzle, drooping jowls in basset; solid spaniel muzzle.
        my=cy+.113
        muzzle=white if j in [0,1,4] else tan*.92
        for s in [-1,1]:
            paint(ellipse(.5+s*.044,my+.018,.070,.081 if j==0 else .063),muzzle,tex*.7,edge*.6,.08)
        paint(ellipse(.5,my-.022,.057,.035),black*.68,.012,.002,.025)
        paint(ellipse(.483,my-.032,.015,.008),[.26,.24,.22],.005,0,0)
        paint(ellipse(.5,my+.044,.003,.033),black,.005,0,0)
        if k%5==2:
            paint(ellipse(.5,my+.087,.036,.045),[.22,.12,.12],.01,.002,.01)
            paint(ellipse(.5,my+.109,.025,.037),[.62,.33,.34],.02,.002,.025)
    # Photographic nuisance variation independent of labels.
    im=np.clip(im,0,1)
    exposure=rng.uniform(.85,1.10)
    cast=np.array([rng.uniform(.96,1.04),1,rng.uniform(.94,1.05)])
    im=np.clip(im*exposure*cast,0,1)
    im=gaussian_filter(im,(rng.uniform(.1,.65),rng.uniform(.1,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.009,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
(root/"render_probes.py").write_text(script)
exec(script)
# A fixed 64-image design per breed; interleaved for 16-sample EXECUTE passes.
inputs=np.stack([render(j,k) for k in range(64) for j in range(8)])
np.save("/work/portraits.npy",inputs)
for b in range(32):
    np.save(f"/work/portrait_batch_{b:02d}.npy",inputs[b*16:(b+1)*16])
np.save("/work/portrait_labels.npy",np.tile(np.arange(8),64))
print("Frozen probe bank:",inputs.shape,"range",inputs.min(),inputs.max())
print("Each pass contains two images of each breed in index order.")
