# WHY: Create a non-adaptive bank of breed-inspired procedural portraits using only world knowledge.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(912775)
N=96
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
# coat, ear type (0 droop, 1 pointed), cat, fluff, head width, muzzle length, pattern
spec=[
([.88,.86,.81],0,0,.15,.64,.28,"patch"),
([.60,.43,.29],1,0,.05,.59,.32,"blaze"),
([.85,.79,.63],1,1,.65,.57,.17,"points"),
([.60,.36,.19],0,0,.10,.60,.23,"boxer"),
([.44,.46,.48],1,1,.40,.61,.16,"solid"),
([.70,.51,.32],1,0,.10,.49,.22,"solid"),
([.59,.56,.48],1,1,.15,.52,.17,"spots"),
([.86,.83,.77],0,0,.05,.50,.43,"pointer"),
([.80,.73,.59],0,0,.95,.60,.23,"havanese"),
([.58,.57,.53],1,0,.95,.60,.28,"sable"),
([.62,.40,.22],0,0,.80,.67,.31,"lion"),
([.50,.41,.30],1,1,.85,.57,.23,"tabby"),
([.12,.105,.09],1,0,.05,.46,.36,"tan"),
([.86,.80,.67],1,1,1.,.64,.08,"solid"),
([.78,.47,.20],1,0,1.,.56,.20,"pom"),
([.69,.58,.42],0,0,.08,.62,.12,"pug")]
out=[]
for seed in range(32):
  for j,(co,ear,cat,fluff,hw,ml,pat) in enumerate(spec):
    # Small viewpoint, position, lighting, coat and texture variations are predetermined by seed.
    angle=rng.normal(0,.10); scale=rng.uniform(.90,1.12)
    x=(X*np.cos(angle)-Y*np.sin(angle))/scale+rng.normal(0,.035)
    y=(X*np.sin(angle)+Y*np.cos(angle))/scale+rng.normal(0,.035)
    coat=np.array(co)*rng.uniform(.84,1.12)
    if seed%8==1 and j in [5,8,13]: coat=np.array([.85,.83,.77])
    if seed%8==2 and j in [0,1,3,5]: coat=np.array([.65,.53,.38])
    bgcol=np.array([[.33,.39,.24],[.52,.49,.42],[.29,.32,.33],[.72,.69,.61]])[seed%4]
    im=np.broadcast_to(bgcol[:,None,None],(3,N,N)).copy()
    bg=gaussian_filter(rng.normal(size=(3,N,N)),(0,7,7))
    bg/=bg.std()+1e-9
    im+=.055*bg
    fine=gaussian_filter(rng.normal(size=(N,N)),.5)
    fine/=fine.std()
    hair=gaussian_filter(rng.normal(size=(N,N)),(.55,1.5))
    hair/=hair.std()
    coarse=gaussian_filter(rng.normal(size=(N,N)),3)
    coarse/=coarse.std()
    fur=.025*fine+(.025+.035*fluff)*hair+.025*coarse
    edge=.012*fluff*hair+.008*coarse
    def ellipse(cx,cy,rx,ry):
        return ((x-cx)/rx)**2+((y-cy)/ry)**2
    def paint(mask,col,shade=0):
        nonlocal_dummy=None
        c=np.asarray(col)
        if c.ndim==1: c=c[:,None,None]
        val=np.broadcast_to(c,(3,N,N))+shade
        alpha=np.clip(mask,0,1)[None]
        im[:]=im*(1-alpha)+val*alpha
    def soft(q, sharp=40):
        return np.clip((1-q)*sharp+.5,0,1)
    # Neck, shoulders and coat ruff.
    body=ellipse(0,1.02,hw*(1.15+.25*fluff),.78)
    paint(soft(body-edge*2),coat[:,None,None]*.85+fur)
    # Ears behind face.
    earcol=coat*.67
    for s in [-1,1]:
      if ear:
        ex=s*(hw*.69)
        ey=-.58 if cat else -.50
        length=(.40 if cat else .52)
        if j==5: length=.68
        if j==12: length=.66
        half=.23 if cat else .25
        t=(y-(ey-length))/(length+.24)
        tri=np.minimum(np.minimum(t,1-t), (half*np.clip(t*1.9,0,1)-np.abs(x-ex))/(half+1e-9))
        emask=np.clip(tri*45+.5+edge*8,0,1)
        paint(emask,earcol[:,None,None]+fur)
        inner=np.clip(tri*33-.6,0,1)
        paint(inner,np.minimum(earcol+.08,[.57,.38,.32])[:,None,None]+fur*.5)
      else:
        eq=ellipse(s*hw*.91,-.17,hw*.34,.47)
        ec=earcol
        if pat in ["boxer","pointer","lion","pug"]: ec=np.array([.20,.14,.095])
        paint(soft(eq-edge*2),ec[:,None,None]+fur)
    # Main head with approximate rounded shading.
    q=ellipse(0,-.04,hw,.72 if cat else .76)
    shade=.13*np.sqrt(np.maximum(0,1-np.minimum(q,1)))-.065*x-.035*y-.07
    headmask=soft(q-edge*(1+fluff))
    facecol=np.broadcast_to(coat[:,None,None],(3,N,N)).copy()
    # Smooth patterned coats.
    if pat=="points":
        mask=np.exp(-((x/.43)**2+((y+.02)/.49)**2))
        facecol=facecol*(1-.86*mask)+np.array([.15,.105,.075])[:,None,None]*.60*mask
    if pat in ["sable","lion"]:
        mask=np.exp(-((x/.48)**2+((y-.05)/.45)**2))
        facecol=facecol*(1-.82*mask)
        if pat=="sable":
            forehead=.15*np.cos(x*21+np.sin(y*12))*np.exp(-((y+.4)/.4)**2)
            facecol+=forehead
    if pat in ["patch","pointer"]:
        p=np.exp(-(((x+.28)/.30)**4+((y+.22)/.48)**4))
        if pat=="pointer":
            p=np.maximum(p,np.exp(-(((x-.31)/.31)**4+((y+.22)/.49)**4)))
        facecol=facecol*(1-p)+np.array([.22,.15,.10])[:,None,None]*p
    if pat in ["tabby","spots"]:
        stripes=(.5+.5*np.cos(33*x+3*np.sin(11*y)))**7
        stripes*=np.exp(-((y+.35)/.46)**2)
        facecol-=.20*stripes
        for k in range(22 if pat=="spots" else 8):
            px,py=rng.uniform([-.5,-.5],[.5,.65])
            dot=np.exp(-((x-px)**2/.0018+(y-py)**2/.003))
            facecol-=.16*dot
    if pat=="tan":
        for s in [-1,1]:
            tanmask=np.exp(-(((x-s*.29)/.13)**4+((y+.25)/.07)**4))
            tanmask=np.maximum(tanmask,np.exp(-(((x-s*.26)/.20)**4+((y-.35)/.25)**4)))
            facecol=facecol*(1-tanmask)+np.array([.60,.36,.16])[:,None,None]*tanmask
    if pat in ["boxer","pug"]:
        black=np.exp(-((x/.40)**4+((y-.28)/.32)**4))
        facecol*=1-.87*black
        for s in [-1,1]:
            black=np.exp(-((x-s*.31)/.16)**2-((y+.10)/.16)**2)
            facecol*=1-.48*black
    if pat in ["blaze","boxer"]:
        blaze=np.exp(-(x/.075)**4-((y+.06)/.55)**6)*.45
        facecol=facecol*(1-blaze)+.88*blaze
    if pat in ["pom","havanese"]:
        facecol+=.12*np.exp(-((x/.46)**2+((y-.32)/.40)**2))
    paint(headmask,facecol+shade+fur)
    # Brow and cheek fur.
    eye_y=-.15 if cat else -.19
    eye_x=hw*(.49 if cat else .52)
    erx=.15 if cat else (.14 if j in [5,15] else .115)
    ery=.095 if cat else (.115 if j in [5,15] else .075)
    for s in [-1,1]:
        ex=s*eye_x
        socket=ellipse(ex,eye_y,erx*1.19,ery*1.40)
        paint(soft(socket,18),np.array([.08,.065,.05]),fur*.20)
        eq=ellipse(ex,eye_y,erx,ery)
        iris=(np.array([.23,.43,.61]) if j==2 else
              np.array([.56,.48,.18]) if cat else np.array([.25,.17,.085]))
        paint(soft(eq,24),iris, .07*np.sqrt(np.maximum(0,1-np.minimum(eq,1))))
        pupil=ellipse(ex+s*.005,eye_y+.005,.025 if cat else erx*.48,ery*.83)
        paint(soft(pupil,30),np.array([.018,.019,.018]))
        glint=ellipse(ex-.030,eye_y-.025,.018,.019)
        paint(soft(glint,25),np.array([.93,.94,.90]))
        # Light lower eyelid and brows.
        if pat=="sable":
            ring=soft(ellipse(ex,eye_y,erx*1.65,ery*1.8))-soft(socket)
            paint(ring,coat*.95,fur*.2)
    # Paired muzzle lobes, with gradual edges.
    my=.27 if cat else .31
    if j==13: my=.15
    mw=.20 if cat else (.25 if j in [0,3,15] else .20)
    mc=coat*.73+.20
    if pat in ["points","boxer","pug","lion"]: mc=coat*.19+.035
    if pat=="tan": mc=np.array([.48,.29,.14])
    for s in [-1,1]:
        mq=ellipse(s*mw*.52,my,mw,.15+ml*.24)
        paint(soft(mq,5),mc[:,None,None]+fur*.5+.06*np.sqrt(np.maximum(0,1-np.minimum(mq,1))))
    # Nose, mouth, whisker dots.
    ny=my-.075
    nrx=.09 if cat else (.15 if j in [0,3,15] else .11)
    nry=.055 if cat else .075
    nq=ellipse(0,ny,nrx,nry)
    nc=np.array([.28,.16,.14]) if cat and pat not in ["points"] else np.array([.035,.032,.028])
    paint(soft(nq,25),nc, .045*np.exp(-((x+.025)/.06)**2-((y-ny+.025)/.025)**2))
    mouth=np.exp(-((y-(my+.10+.13*np.abs(x))) / .012)**2)*(np.abs(x)<mw*.9)
    paint(mouth,np.array([.09,.07,.055]))
    phil=(np.abs(x)<.009)&(y>ny+nry*.7)&(y<my+.11)
    paint(phil.astype(float),np.array([.11,.08,.06]))
    for s in [-1,1]:
        for k in range(3):
            dot=ellipse(s*(.10+.04*(k%2)),my+.02+.04*(k//2),.009,.009)
            paint(soft(dot),np.array([.17,.14,.11]))
        if cat:
            for k in range(3):
                liney=my+.05+(k-1)*.04+(s*x-.16)*(.10+(k-1)*.20)
                line=np.exp(-((y-liney)/.005)**2)*(s*x>.16)*(s*x<.69)
                paint(line*.52,np.array([.83,.81,.74]))
    # Camera-like blur, exposure and sensor variation.
    im=gaussian_filter(im,(0,rng.uniform(.2,.6),rng.uniform(.2,.6)))
    im=np.clip(im*rng.uniform(.88,1.12)+rng.normal(0,.008,im.shape),0,1)
    coords=np.linspace(0,N-1,64)
    gy,gx=np.meshgrid(coords,coords,indexing="ij")
    small=np.array([map_coordinates(im[c],[gy,gx],order=1) for c in range(3)])
    out.append((small-.5)/.25)
out=np.array(out,np.float32)
np.save("/work/portraits.npy",out)
for b in range(32): np.save(f"/work/portrait_{b:02d}.npy",out[b*16:(b+1)*16])
print("Saved",out.shape,"range",out.min(),out.max())
