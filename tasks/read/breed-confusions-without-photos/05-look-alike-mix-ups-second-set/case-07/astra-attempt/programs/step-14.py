# WHY: Construct a second, anatomy-based synthetic probe family from breed knowledge, without reading EXECUTE results.
import numpy as np
from pathlib import Path
script=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
N=192
Y,X=np.mgrid[0:N,0:N]/(N-1)
def cat(j,k):
    rng=np.random.default_rng(450019+977*k)
    scale=rng.uniform(.88,1.08)
    x=(X-.5)/scale+.5+rng.uniform(-.035,.035)
    y=(Y-.5)/scale+.5+rng.uniform(-.035,.035)
    if k%2: x=1-x
    theta=rng.uniform(-.09,.09)
    dx=x-.5; dy=y-.46
    x=.5+np.cos(theta)*dx-np.sin(theta)*dy
    y=.46+np.sin(theta)*dx+np.cos(theta)*dy
    smooth=gaussian_filter(rng.normal(size=(N,N)),8); smooth/=smooth.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.7); fine/=fine.std()
    edgefield=gaussian_filter(rng.normal(size=(N,N)),1);edgefield/=edgefield.std()
    backgrounds=[[.50,.43,.34],[.30,.36,.22],[.69,.68,.66],[.19,.20,.23]]
    im=np.clip(np.array(backgrounds[k%4])+.055*smooth[:,:,None],0,1)
    # Radially oriented fur, computed as a texture, not with any network.
    angle=np.arctan2(y-.50,x-.5)
    radius=np.sqrt((x-.5)**2+(y-.5)**2)
    furbase=gaussian_filter(rng.normal(size=(256,512)),(2.3,.6))
    furbase/=furbase.std()
    fur=map_coordinates(furbase,[np.clip(radius*420,0,255),
        (angle+np.pi)/(2*np.pi)*511],order=1,mode="wrap")
    long=j!=7
    hair={2:.018,5:.028,6:.021,7:.004}[j]
    body=np.array([.84,.80,.70])
    point=np.array([.19,.135,.105])
    t=k%10
    if t in [7,8]: point=np.array([.35,.36,.36]);body=np.array([.79,.79,.75])
    if t==9:point=np.array([.37,.25,.19]);body=np.array([.84,.76,.64])
    if j==7:body=body*np.array([.98,.94,.87])
    persian_cols=[[.90,.88,.81],[.84,.83,.79],[.67,.68,.67],[.60,.60,.60],
                  [.76,.56,.34],[.71,.47,.24],[.32,.33,.32],[.88,.83,.72],
                  [.55,.49,.41],[.40,.38,.34]]
    if j==5:body=np.array(persian_cols[t])
    white=np.array([.91,.89,.82])
    def ell(cx,cy,rx,ry,ang=0):
        u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
        v=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)
        return 1-(u/rx)**2-(v/ry)**2
    def blend(mask,col,shade=1,texture=.035):
        nonlocal im
        c=np.asarray(col)
        if c.ndim==1:c=np.broadcast_to(c,im.shape)
        z=np.asarray(shade)
        if z.ndim:z=z[:,:,None]
        c=np.clip(c*z+texture*(.75*fur+.25*fine)[:,:,None],0,1)
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+c*a
    def obj(d,col,hairsize=0,shade=True,texture=.035):
        a=np.clip(.5+(d+hairsize*edgefield)/.045,0,1)
        sh=.77+.22*np.sqrt(np.maximum(0,d))+.09*(.5-x) if shade else 1
        blend(a,col,sh,texture)
    # Furred chest and shoulders.
    chest=ell(.5,.91,.35 if long else .27,.43)
    obj(chest,body,hair*2,True,.035 if long else .017)
    # Ears: triangular outer silhouette, inner concha and dark rims.
    def tri(verts):
        z=[]
        for (a,b),(c,d) in zip(verts,verts[1:]+verts[:1]):
            z.append(((c-a)*(y-b)-(d-b)*(x-a))/(np.hypot(c-a,d-b)+1e-9))
        z=np.stack(z)
        return np.maximum(z.min(0),(-z).min(0))*9
    ew=.16 if j==7 else (.12 if j==5 else .145)
    top=.045 if j==7 else (.14 if j==5 else .075)
    for s in [-1,1]:
        ex=.5+s*.205
        ec=point if j!=5 else body*.8
        obj(tri([(ex-s*ew,.34),(ex+s*ew*.8,.31),(ex+s*.048,top)]),ec,hair,True,.027)
        obj(tri([(ex-s*ew*.48,.30),(ex+s*ew*.43,.285),(ex+s*.04,top+.06)]),
            ec*.65+np.array([.12,.065,.065]),hair*.3,False,.017)
    # The non-Persian lower face narrows, while the Persian has a broad round face.
    cy=.455; ry=.305 if j!=5 else .275
    rx=.275 if j==7 else (.32 if j==5 else .305)
    lower=np.clip((y-.47)/.30,0,1)
    narrowing=.33 if j==7 else (.09 if j==5 else .24)
    width=rx*(1-narrowing*lower)
    d=1-((x-.5)/width)**2-((y-cy)/ry)**2
    col=np.broadcast_to(body,im.shape).copy()
    if j!=5:
        # The dark points fade into light forehead and side ruff.
        md=((x-.5)/(.23 if j!=7 else .24))**2+((y-.47)/.255)**2
        m=np.clip((1.16-md)*2.2,0,1)
        m*=np.clip((y-.19)*7,0,1)
        col=col*(1-m[:,:,None])+point*m[:,:,None]
        # Brown highlights around eyes and nasal bridge retain facial relief.
        bridge=np.exp(-((x-.5)/.060)**2-((y-.44)/.13)**2)
        col+=bridge[:,:,None]*np.array([.055,.045,.032])
        if j==6:
            # Bicolor (60%), mitted (20%), and colorpoint (20%) Ragdolls.
            if t<6:
                w=np.maximum(0,(y-.285)*.62)
                v=np.clip((w-np.abs(x-.5))*110+.5,0,1)
                col=col*(1-v[:,:,None])+white*v[:,:,None]
            elif t<8:
                m=np.clip((y-.60)*25,0,1)
                col=col*(1-m[:,:,None])+white*m[:,:,None]
    elif t in [2,3,8,9]:
        # Subtle gray/tabby markings and a lighter muzzle.
        stripe=np.maximum(0,np.cos((x-.5)*85+np.sin(y*25)))
        stripe*=np.clip((.5-y)*6,0,1)
        col-=stripe[:,:,None]*.10
    # Surface shading adds eye sockets and cheek/nose relief.
    z=np.sqrt(np.maximum(0,d))
    shade=.64+.34*z+.13*(.5-x)
    for s in [-1,1]:
        shade-=.12*np.exp(-((x-(.5+s*.12))/.085)**2-((y-.43)/.055)**2)
    shade+=.06*np.exp(-((x-.5)/.08)**2-((y-.57)/.12)**2)
    a=np.clip(.5+(d+hair*edgefield)/.05,0,1)
    blend(a,col,shade,.042 if long else .020)
    # Ruff fringes and cheek fluff are brighter but retain dark central cheeks.
    if long:
        for s in [-1,1]:
            dc=ell(.5+s*.225,.59,.095,.16,s*-.15)
            cc=body if j!=5 else body*.98
            aa=np.clip(dc*1.2,0,1)*np.clip((np.abs(x-.5)-.18)*14,0,1)*.58
            blend(aa,cc,.87,.05)
    # Almond-shaped eyes, realistic dark rims and upper-lid shadows.
    ey=.435 if j!=5 else .44
    sep=.121 if j!=5 else .136
    erx=.060 if j!=5 else .065
    ery=.030 if j!=5 else .043
    for s in [-1,1]:
        ex=.5+s*sep
        tilt=s*.12
        obj(ell(ex,ey,erx*1.13,ery*1.15,tilt),[.07,.055,.045],0,False,.004)
        iris=np.array([.27,.49,.66]) if j!=5 else np.array([.66,.45,.16])
        if j==5 and t in [0,7]:iris=np.array([.47,.58,.49])
        dd=ell(ex,ey,erx,ery,tilt)
        ic=np.broadcast_to(iris,im.shape).copy()
        irisrad=np.sqrt(((x-ex)/erx)**2+((y-ey)/ery)**2)
        ic*=np.clip(.85+.25*np.cos(irisrad*5),.5,1.1)[:,:,None]
        obj(dd,ic,0,False,.006)
        obj(ell(ex+.002,ey,.009 if k%3 else .017,ery*.96),[.025,.03,.035],0,False,.002)
        obj(ell(ex-.014,ey-.010,.008,.007),[.91,.95,.96],0,False,0)
        obj(ell(ex+.019,ey+.011,.0035,.003),[.55,.65,.68],0,False,0)
        # Upper eyelid rather than a fully outlined cartoon eye.
        lid=ey-ery*np.sqrt(np.clip(1-((x-ex)/erx)**2,0,1))
        lidmask=np.exp(-((y-lid)/.004)**2)*(np.abs(x-ex)<erx)
        blend(lidmask*.65,[.055,.045,.035],1,0)
    # Flat Persian nose sits close to eyes; others have a longer bridge.
    ny=.511 if j==5 else (.59 if j==7 else .565)
    if j==5:mc=body*1.03
    elif j==6 and t<8:mc=white
    else:mc=point*1.12+np.array([.025,.02,.015])
    for s in [-1,1]:
        obj(ell(.5+s*.047,ny+.047,.067,.050 if j!=5 else .046),mc,hair*.25,True,.019)
    nose=np.array([.55,.31,.30]) if j==5 or (j==6 and t<6) else np.array([.12,.075,.07])
    obj(tri([(.463,ny),(.537,ny),(.5,ny+.040)]),nose,0,False,.007)
    obj(ell(.483,ny+.010,.010,.004),nose*.50,0,False,0)
    obj(ell(.517,ny+.010,.010,.004),nose*.50,0,False,0)
    obj(ell(.5,ny+.048,.003,.016),[.14,.105,.09],0,False,.002)
    for s in [-1,1]:
        mouth=ny+.063+.35*((x-.5)*s)
        line=np.exp(-((y-mouth)/.003)**2)*((x-.5)*s>0)*((x-.5)*s<.050)
        blend(line*.8,[.16,.12,.105],1,0)
    # Whisker follicles and fine curved whiskers.
    for s in [-1,1]:
        for f in range(3):
            fx=.5+s*(.045+.011*(f%2));fy=ny+.038+.014*f
            obj(ell(fx,fy,.0023,.0023),[.18,.15,.12],0,False,0)
        for t2 in [-1,0,1]:
            dist=(x-.5)*s
            line=ny+.058+t2*.013+t2*.12*(dist-.055)-.20*(dist-.10)**2
            a=np.exp(-((y-line)/.0011)**2)*(dist>.055)*(dist<.34)
            blend(a*.43,[.86,.85,.79],1,0)
    im=np.clip(im*rng.uniform(.90,1.09)*np.array([rng.uniform(.97,1.03),1,rng.uniform(.96,1.04)]),0,1)
    im=gaussian_filter(im,(rng.uniform(.3,.8),rng.uniform(.3,.8),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/cat_anatomy.py").write_text(script)
exec(script)
ids=[2,5,6,7]
A=np.stack([cat(j,k) for k in range(48) for j in ids])
np.save("/work/cat_anatomy.npy",A)
for b in range(12):
    np.save(f"/work/cat_batch_{b:02d}.npy",A[16*b:16*(b+1)])
print("Fixed independent cat probes:",A.shape)
