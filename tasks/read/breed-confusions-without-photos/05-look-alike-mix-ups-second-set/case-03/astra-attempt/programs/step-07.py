# WHY: Preconstruct non-adaptive diagnostic inputs from breed appearance knowledge, and candidate maps from the public law.
# This code does not evaluate the network or use any network outputs.
import numpy as np, itertools, json
from scipy.ndimage import gaussian_filter
from pathlib import Path
root=Path("/work")
names=["American Bulldog","American Pit Bull Terrier","Birman","Boxer","Persian","Ragdoll","Siamese","Staffordshire Bull Terrier"]
quads=[[0,1,3,7],[2,4,5,6]]
def allowed_perms(q):
    ans=[]
    for p in itertools.permutations(q):
        d=dict(zip(q,p)); seen=set(); lens=[]
        for x in q:
            if x not in seen:
                y=x; n=0
                while y not in seen:
                    seen.add(y); n+=1; y=d[y]
                lens.append(n)
        if sorted(lens) in [[1,1,1,1],[1,1,2],[2,2],[4]]:
            ans.append(p)
    return ans
maps=[]
for pd in allowed_perms(quads[0]):
    for pc in allowed_perms(quads[1]):
        m=np.arange(8)
        m[quads[0]]=pd; m[quads[1]]=pc
        maps.append(m)
maps=np.array(maps)
np.save("/work/frozen_candidate_maps.npy",maps)
np.save("/work/frozen_candidate_scores.npy",np.eye(8,dtype=np.float64)[maps])

N=128
base_y,base_x=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def render(j,seed):
    rng=np.random.default_rng(seed)
    ang=rng.uniform(-.11,.11); scale=rng.uniform(.83,1.18)
    X=(np.cos(ang)*base_x+np.sin(ang)*base_y)*scale+rng.uniform(-.09,.09)
    Y=(-np.sin(ang)*base_x+np.cos(ang)*base_y)*scale+rng.uniform(-.12,.09)
    noise=rng.normal(size=(N,N))
    fine=gaussian_filter(noise,.55)
    med=gaussian_filter(noise,2); med/=med.std()
    low=gaussian_filter(rng.normal(size=(N,N)),9); low/=low.std()
    outdoor=rng.random()<.35
    bg=np.array([.30,.39,.22]) if outdoor else np.array([.48,.40,.33])
    bg+=rng.uniform(-.12,.12,3)
    im=np.clip(bg[None,None,:]+(.045*low+.025*med)[:,:,None],0,1)
    if not outdoor:
        floor=np.clip((Y-.15)*4,0,1)
        wood=np.array([.38,.28,.20])+rng.uniform(-.08,.08,3)
        im=im*(1-floor[:,:,None])+wood*floor[:,:,None]
        im+=.015*np.sin(32*Y+4*med)[:,:,None]*floor[:,:,None]
    longfur=j in [2,4,5]
    tex=(.035 if longfur else .018)*fine+(.014 if longfur else .009)*med
    edge=(.018 if longfur else .003)*med
    def blend(mask,col):
        nonlocal im
        mask=np.clip(mask,0,1)[:,:,None]
        col=np.asarray(col)
        im=im*(1-mask)+col*mask
    def oval(cx,cy,rx,ry,col,fur=False,shade=True):
        q=((X-cx)/rx)**2+((Y-cy)/ry)**2
        m=np.clip((1-np.sqrt(q)+(edge if fur else 0))*70+.5,0,1)
        c=np.asarray(col)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade:
            z=np.sqrt(np.maximum(1-q,0))
            sh=.78+.23*z-.10*(X-cx)/rx-.045*(Y-cy)/ry
            c=c*sh[:,:,None]
        c=c+tex[:,:,None]*(1 if fur else .4)
        blend(m,c)
        return m
    def tri(points,col):
        a,b,c=np.asarray(points)
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        p=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
        q=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den
        m=np.clip(np.minimum(np.minimum(p,q),1-p-q)*90+.5,0,1)
        blend(m,np.asarray(col)+tex[:,:,None])
    def line(a,b,width,col,alpha=1):
        ax,ay=a; bx,by=b
        t=np.clip(((X-ax)*(bx-ax)+(Y-ay)*(by-ay))/((bx-ax)**2+(by-ay)**2),0,1)
        dist=np.sqrt((X-ax-t*(bx-ax))**2+(Y-ay-t*(by-ay))**2)
        blend(np.clip((width-dist)*90+.5,0,1)*alpha,col)
    white=np.array([.91,.89,.83])+rng.uniform(-.035,.035)
    seal=np.array([.22,.16,.13])+rng.uniform(-.05,.06)
    blue=np.array([.43,.46,.48])+rng.uniform(-.06,.06)
    cx=rng.uniform(-.035,.035); cy=-.20+rng.uniform(-.04,.03)
    if j in [2,4,5,6]:
        if j==2:
            coat=np.array([.84,.79,.66])+rng.uniform(-.04,.04)
            point=seal if rng.random()<.75 else blue
            hx,hy=.405,.39; ear=.29; eye_col=np.array([.28,.58,.78])
        elif j==5:
            coat=np.array([.91,.88,.81])+rng.uniform(-.04,.04)
            point=seal if rng.random()<.50 else blue
            hx,hy=.435,.405; ear=.29; eye_col=np.array([.30,.60,.82])
        elif j==6:
            coat=np.array([.77,.69,.52])+rng.uniform(-.055,.055)
            point=seal if rng.random()<.82 else blue
            hx,hy=.34,.36; ear=.35; eye_col=np.array([.27,.58,.81])
        else:
            coats=[[.88,.86,.79],[.70,.70,.70],[.47,.48,.50],[.78,.56,.34],[.90,.88,.82]]
            coat=np.array(coats[rng.integers(len(coats))])+rng.uniform(-.035,.035)
            point=coat*.65; hx,hy=.46,.40; ear=.20
            eye_col=np.array([.75,.49,.13]) if rng.random()<.75 else np.array([.36,.61,.76])
        oval(cx,.63,.43 if j!=6 else .32,.69,coat,True)
        if j in [2,5]:
            oval(cx,.48,.29,.41,white,True)
        for side in [-1,1]:
            oval(cx+side*.23,.87,.115,.37,coat,True)
            oval(cx+side*.23,.98,.14,.105,white if j in [2,5] else point,True)
        # Pointed ears, behind the head.
        for side in [-1,1]:
            ex=cx+side*hx*.72
            tri([(ex-side*.16,cy-.19),(ex+side*.15,cy-.17),
                 (ex+side*.045,cy-hy-ear)], point if j!=4 else coat*.89)
            tri([(ex-side*.075,cy-.22),(ex+side*.08,cy-.21),
                 (ex+side*.04,cy-hy-ear*.72)], point*.70+np.array([.10,.035,.035]))
        fx=(X-cx)/hx; fy=(Y-cy)/hy
        col=np.broadcast_to(coat,(N,N,3)).copy()
        if j!=4:
            q=(fx/.87)**2+((fy-.05)/.96)**2
            mask=np.clip((1.12-q)*2.2,0,1)
            col=col*(1-mask[:,:,None])+point*mask[:,:,None]
            if j==5 and rng.random()<.65:
                # White inverted-V facial blaze, a common bicolour Ragdoll marking.
                width=np.clip(.06+.40*(fy+.40),.015,.52)
                blaze=np.clip((width-abs(fx))*35,0,1)*np.clip((fy+.68)*12,0,1)
                col=col*(1-blaze[:,:,None])+white*blaze[:,:,None]
        elif rng.random()<.13:
            q=(fx/.72)**2+((fy-.08)/.82)**2
            mask=np.clip((1-q)*1.5,0,1)
            col=col*(1-mask[:,:,None])+seal*mask[:,:,None]
        oval(cx,cy,hx,hy,col,True)
        # Muzzle cheeks.
        my=cy+(.13 if j!=4 else .085)
        muzzle=(coat*.85 if j==4 else point*1.10)
        if j==5: muzzle=white*.97
        for side in [-1,1]:
            oval(cx+side*.085,my,.115,.085,muzzle,True)
        ey=cy-.045 if j!=4 else cy-.005
        ex=.165 if j!=6 else .14
        for side in [-1,1]:
            oval(cx+side*ex,ey,.089 if j==4 else .079,.057,[.09,.075,.065],False,False)
            oval(cx+side*ex,ey,.060,.047,eye_col,False,True)
            oval(cx+side*ex+.006,ey,.017,.041,[.018,.02,.025],False,False)
            oval(cx+side*ex-.017,ey-.019,.012,.010,[.94,.96,.98],False,False)
        ny=cy+(.11 if j!=4 else .06)
        nose=[.26,.13,.13] if j!=5 else [.65,.36,.36]
        tri([(cx-.037,ny),(cx+.037,ny),(cx,ny+.032)],nose)
        line((cx,ny+.025),(cx,ny+.075),.005,[.17,.12,.12])
        for side in [-1,1]:
            line((cx,ny+.075),(cx+side*.065,ny+.091),.004,[.17,.12,.12],.7)
            for h in range(3):
                line((cx+side*.08,ny+.055+h*.018),
                     (cx+side*(.35+.035*h),ny+.005+h*.065),.0025,[.82,.80,.75],.65)
    else:
        if j==0:
            coat=white; hx,hy=.455,.42; br=.50
            patch=np.array([.38,.25,.16]) if rng.random()<.60 else np.array([.16,.15,.14])
        elif j==1:
            coat=np.array([[.57,.40,.25],[.43,.46,.48],[.25,.22,.20],[.75,.66,.48],[.82,.81,.75]][rng.integers(5)])
            hx,hy=.415,.42; br=.44; patch=coat*.75
        elif j==3:
            coat=np.array([.59,.34,.16])+rng.uniform(-.07,.07)
            hx,hy=.385,.445; br=.44; patch=seal*.80
        else:
            coat=np.array([[.15,.145,.14],[.24,.20,.16],[.45,.47,.49],[.52,.35,.21],[.79,.78,.73]][rng.choice(5,p=[.30,.27,.20,.15,.08])])
            hx,hy=.45,.38; br=.46; patch=coat*.8
        # Some brindle-like low-amplitude striping, fixed by the generative law.
        brindle=(j in [1,3,7] and rng.random()<.30)
        bodycol=np.broadcast_to(coat,(N,N,3)).copy()
        if brindle: bodycol*= (1-.13*(1+np.sin(45*X+8*Y+3*med))/2)[:,:,None]
        oval(cx,.65,br,.77,bodycol,False)
        if j==0 or rng.random()<.85:
            oval(cx,.59,.22 if j!=0 else .33,.41,white,False)
        for side in [-1,1]:
            oval(cx+side*br*.59,.91,.12,.43,coat,False)
            if j in [0,3] or rng.random()<.45:
                oval(cx+side*br*.59,1.0,.14,.13,white,False)
        # Folded ears.
        for side in [-1,1]:
            ex=cx+side*hx*.90
            if j==3:
                tri([(ex-side*.14,cy-.33),(ex+side*.17,cy-.29),(ex+side*.12,cy+.04)],patch)
                oval(ex+side*.035,cy-.09,.115,.20,patch,False)
            else:
                tri([(ex-side*.13,cy-.27),(ex+side*.12,cy-.43),(ex+side*.17,cy-.06)],patch)
                tri([(ex-side*.03,cy-.24),(ex+side*.12,cy-.33),(ex+side*.16,cy-.10)],patch*.66)
        fx=(X-cx)/hx; fy=(Y-cy)/hy
        col=np.broadcast_to(coat,(N,N,3)).copy()
        if brindle: col*= (1-.12*(1+np.sin(41*X+11*Y+2*med))/2)[:,:,None]
        if j==0:
            side=rng.choice([-1,1])
            m=np.clip((1-((fx-side*.58)/.58)**2-((fy+.18)/.85)**2)*5,0,1)
            if rng.random()<.80: col=col*(1-m[:,:,None])+patch*m[:,:,None]
        if j==3:
            m=np.clip((1-(fx/.74)**2-((fy-.39)/.75)**2)*3,0,1)
            col=col*(1-m[:,:,None])+patch*m[:,:,None]
        if (j==0) or (j in [1,3,7] and rng.random()<.45):
            blaze=np.clip((.08+.12*np.maximum(fy,0)-abs(fx))*25,0,1)
            col=col*(1-blaze[:,:,None])+white*blaze[:,:,None]
        oval(cx,cy,hx,hy,col,False)
        ey=cy-.04; ex=hx*.46
        for side in [-1,1]:
            oval(cx+side*ex,ey,.071,.045,[.12,.09,.07],False,False)
            oval(cx+side*ex,ey,.040,.035,[.36,.24,.12],False,True)
            oval(cx+side*ex,ey,.023,.031,[.018,.019,.018],False,False)
            oval(cx+side*ex-.012,ey-.013,.009,.008,[.92,.92,.86],False,False)
            line((cx+side*(ex-.04),ey-.075),(cx+side*(ex+.08),ey-.06),.012,coat*.70,.6)
        my=cy+.17
        muz=patch if j==3 else (white*.87 if j==0 else coat*.85)
        for side in [-1,1]:
            oval(cx+side*.105,my,.155 if j!=1 else .14,.15,muz,False)
            line((cx+side*.025,my+.10),(cx+side*.18,my+.13),.009,[.16,.12,.10],.8)
        oval(cx,my-.043,.10,.064,[.065,.057,.05],False,True)
        for side in [-1,1]:
            oval(cx+side*.05,my-.036,.026,.016,[.014,.014,.014],False,False)
        line((cx,my+.005),(cx,my+.11),.008,[.12,.09,.075])
        if j in [0,3,7]:
            line((cx-.17,cy+.015),(cx-.12,cy+.11),.008,coat*.50,.55)
            line((cx+.17,cy+.015),(cx+.12,cy+.11),.008,coat*.50,.55)
    # Fixed camera/illumination variation, independent of weights and outputs.
    im=gaussian_filter(im,(rng.uniform(.15,.65),rng.uniform(.15,.65),0))
    im=im*rng.uniform(.84,1.12)*rng.uniform(.94,1.06,(1,1,3))
    im+=rng.normal(0,.006,im.shape)
    im=np.clip(im,0,1).reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

samples=[]; labels=[]; seeds=[]
# Two fixed illustrations per breed per batch; 32 batches, 64 per breed.
for batch in range(32):
    for rep in range(2):
        for j in range(8):
            seed=208019+batch*1000+rep*100+j
            samples.append(render(j,seed)); labels.append(j); seeds.append(seed)
samples=np.stack(samples)
np.save("/work/fixed_illustrations.npy",samples)
np.save("/work/illustration_labels.npy",labels)
for b in range(32):
    np.save(f"/work/illustration_batch_{b:02d}.npy",samples[b*16:(b+1)*16].reshape(16,-1))
json.dump({"names":names,"seeds":seeds,"batches":32,
           "purpose":"fixed non-adaptive diagnostic illustrations, not photographs"},
          open("/work/illustration_manifest.json","w"))
print("Frozen candidate maps:",maps.shape)
print("Illustrations:",samples.shape,"range",float(samples.min()),float(samples.max()))
print("Pixel-space RGB means by breed:")
for j in range(8):
    a=samples[np.array(labels)==j]
    print(j,names[j],np.round((a.mean((0,2,3))*.25+.5),3))
