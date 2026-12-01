
import numpy as np, json
from scipy.ndimage import gaussian_filter
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def sigmoid(v): return 1/(1+np.exp(np.clip(-v,-60,60)))
def ell(cx,cy,rx,ry,soft=80):
    return sigmoid(soft*(1-((X-cx)/rx)**2-((Y-cy)/ry)**2))
def tri(points):
    p=np.array(points); masks=[]
    a,b=p[1]-p[0],p[2]-p[0]
    orient=a[0]*b[1]-a[1]*b[0]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        d=(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0])
        masks.append(sigmoid(np.sign(orient)*d*300))
    return np.prod(masks,axis=0)
def render(shape,coat,bg,seed,opts=None):
    opts={} if opts is None else opts
    r=np.random.default_rng(seed)
    noise=r.normal(size=(N,N))
    fine=gaussian_filter(noise,(1.8,.45)); fine/=fine.std()
    med=gaussian_filter(noise,3); med/=med.std()
    low=gaussian_filter(r.normal(size=(N,N)),12); low/=low.std()
    base=np.array([.27,.36,.16]) if bg=="green" else np.array(opts.get("bgcolor",[.48,.43,.36]))
    amp=np.array([.05,.07,.04]) if bg=="green" else np.array([.09,.08,.07])
    image=np.clip(base+low[:,:,None]*amp+fine[:,:,None]*.012,0,1)
    pointed=shape in ["pointed_sleek","pointed_fluffy"]
    fluffy=shape=="pointed_fluffy"
    broad=shape in ["pointed_fluffy","folded_broad"]
    hw=opts.get("hw",.47 if broad else .385)
    hh=opts.get("hh",.43 if shape=="folded_broad" else .47)
    cy=-.20
    main,secondary,pattern={
      "cream_point":([.79,.72,.59],[.17,.12,.095],"point"),
      "gray_whiteV":([.69,.69,.66],[.28,.29,.30],"V"),
      "white_patch":([.86,.84,.79],[.37,.22,.13],"patch"),
      "tan_mask":([.59,.35,.16],[.11,.09,.08],"muzzle"),
      "black_bib":([.105,.10,.095],[.83,.81,.77],"bib"),
      "bluegray_bib":([.35,.38,.41],[.83,.81,.77],"bib"),
      "orange":([.71,.43,.20],[.76,.51,.26],"plain"),
      "white":([.86,.85,.81],[.90,.88,.84],"plain"),
    }[coat]
    main=np.array(opts.get("main",main)); sec=np.array(opts.get("secondary",secondary))
    pattern=opts.get("pattern",pattern)
    def put(mask,color,shade=None,tex=.025):
        nonlocal image
        color=np.asarray(color)
        if color.ndim==1: color=np.broadcast_to(color,(N,N,3))
        if shade is None: shade=np.ones((N,N))
        fg=color*shade[:,:,None]+(tex+opts.get("fur",.035))*fine[:,:,None]+.018*med[:,:,None]
        image=image*(1-mask[:,:,None])+fg*mask[:,:,None]
    body=ell(0,.75,.50 if pointed else .58,.85)
    bshade=.79+.19*np.sqrt(np.maximum(0,1-(X/.63)**2))-.04*Y
    bcolor=np.broadcast_to(main,(N,N,3)).copy()
    if pattern in ["V","bib","patch"] or opts.get("bib",False):
        bib=ell(0,.77,.28,.61)
        bcolor=bcolor*(1-bib[:,:,None])+np.array([.88,.87,.82])*bib[:,:,None]
    put(body,bcolor,bshade,.035 if fluffy else .018)
    if opts.get("ruff",False):
        rr=np.sqrt((X/.67)**2+((Y+.02)/.70)**2)
        ruff=sigmoid(55*(1-rr+.045*med+.018*fine))
        put(ruff,main,.85+.1*np.sqrt(np.maximum(0,1-(X/.7)**2)),.07)
    for side in [-1,1]:
        if pointed:
            ear=tri([(side*.17,-.49),(side*(.48 if broad else .46),-.99),(side*.49,-.32)])
            inner=tri([(side*.245,-.49),(side*.445,-.89),(side*.425,-.41)])
        else:
            ear=tri([(side*.19,-.59),(side*.60,-.46),(side*.48,-.04)])
            inner=tri([(side*.28,-.52),(side*.54,-.43),(side*.465,-.13)])
        if pointed and opts.get("small_ears",False):
            ear=tri([(side*.17,-.49),(side*.37,-.82),(side*.49,-.32)])
            inner=tri([(side*.245,-.49),(side*.355,-.75),(side*.425,-.41)])
        earcolor=sec if pattern in ["point","V","muzzle"] else main*.72
        put(ear,earcolor,tex=.02)
        put(inner*.55,earcolor*.65+np.array([.09,.035,.035]),tex=.01)
    rad=np.sqrt((X/hw)**2+((Y-cy)/hh)**2)
    fringe=(opts.get("fringe",.045)*med+.02*fine) if fluffy else .002*med
    head=sigmoid((1-rad+fringe)*(65 if fluffy else 140))
    shade=.56+.39*np.sqrt(np.maximum(0,1-(X/hw)**2*.7-((Y-cy)/hh)**2*.5))-.055*X
    hc=np.broadcast_to(main,(N,N,3)).copy()
    if pattern=="point":
        pm=ell(0,-.14,hw*opts.get("maskwidth",.84),hh*opts.get("maskheight",.84),17)
        hc=hc*(1-pm[:,:,None])+sec*pm[:,:,None]
    if pattern=="V":
        vwhite=sigmoid(65*((.03+(Y+.45)*.48)-np.abs(X)))
        darkmask=1-vwhite
        hc=hc*(1-darkmask[:,:,None])+sec*darkmask[:,:,None]
    if pattern=="patch":
        pm=ell(-.25,-.32,.24,.34,20)
        hc=hc*(1-pm[:,:,None])+sec*pm[:,:,None]
    if pattern=="muzzle":
        pm=ell(0,.07,.29 if not pointed else .20,.25,30)
        hc=hc*(1-pm[:,:,None])+sec*pm[:,:,None]
    if opts.get("blaze",0)>0:
        blaze=sigmoid(100*(opts["blaze"]-np.abs(X)))*sigmoid(50*(Y+.32))
        hc=hc*(1-blaze[:,:,None])+np.array([.89,.87,.83])*blaze[:,:,None]
    put(head,hc,shade,.043 if fluffy else .018)
    if pointed: mx,my,mrx,mry=.075,(-.075 if opts.get("flat",False) else .075),.102,.074
    else: mx,my,mrx,mry=.105,.11,.145 if broad else .12,.145
    muzzlecolor=main*.95
    if pattern in ["point","muzzle"]: muzzlecolor=sec*1.23
    if pattern in ["V","patch","bib"]: muzzlecolor=np.array([.81,.80,.76])
    for side in [-1,1]:
        put(ell(side*mx,my,mrx,mry,42)*head,muzzlecolor,1-.12*(Y-my),.014)
    eye_x=.205 if broad else .17
    ey=-.23 if opts.get("flat",False) else -.255
    for side in [-1,1]:
        put(ell(side*eye_x,ey,.075 if broad else .063,.045,70),[.065,.052,.045],tex=.003)
        iris=[.35,.54,.62] if pattern in ["point","V"] else [.49,.38,.18]
        put(ell(side*eye_x,ey,.036,.032,65),iris,tex=.004)
        put(ell(side*eye_x,ey,.012 if pointed else .020,.028,80),[.025,.025,.024],tex=.002)
        put(ell(side*eye_x-.010,ey-.011,.008,.007,90),[.91,.92,.90],tex=0)
    ny=(-.16 if opts.get("flat",False) else .045) if pointed else .075
    nr=.051 if pointed else (.106 if broad else .088)
    put(tri([(-nr,ny-.023),(nr,ny-.023),(0,ny+.045)]),[.075,.055,.050],tex=.005)
    put(ell(-nr*.28,ny-.015,nr*.28,.009),[.27,.24,.22],tex=0)
    mouth=sigmoid(200*(.006-np.abs(X)))*sigmoid(150*(Y-(ny+.025)))*sigmoid(150*((my+.07)-Y))
    mouth+=np.exp(-((Y-(my+.065+.07*np.abs(X))) / .009)**2)*sigmoid(90*(.12-np.abs(X)))
    put(np.clip(mouth,0,.75),[.10,.075,.065],tex=0)
    if pointed:
        for side in [-1,1]:
            for k in [-1,0,1]:
                line=np.exp(-((Y-(.115+k*.035+side*X*k*.11))/.0035)**2)
                line*=sigmoid(80*(side*X-.09))*sigmoid(70*(.37-side*X))
                put(line*.40,[.76,.74,.69],tex=0)
    image=gaussian_filter(image,(.45,.45,0))
    image=image.reshape(64,2,64,2,3).mean(axis=(1,3))
    return (np.clip(image,0,1).transpose(2,0,1)-.5)*4
