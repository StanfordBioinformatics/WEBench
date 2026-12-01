# WHY: Construct a fixed, non-adaptive set of procedural visual probes using general appearance knowledge.
# This code renders images only; it does not run the supplied network or fit anything to its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
def render(breed,version,N=192):
    rng=np.random.default_rng(202607+version*103+breed*1009)
    yy,xx=np.mgrid[0:N,0:N].astype(float)
    x=(xx/(N-1)-.5)*2; y=(yy/(N-1)-.5)*2
    shiftx=[-.07,.04,0,.09,-.03,.06,-.08,0][version]
    shifty=[.02,-.03,.04,0,-.04,.03,0,.02][version]
    scale=[1,.9,1.06,.95,.80,.88,1.02,.83][version]
    x=(x-shiftx)/scale; y=(y-shifty)/scale
    cat=breed in [2,4,5,6]
    long=breed in [2,4,5]
    bgcolors=[(.35,.42,.28),(.50,.45,.39),(.67,.63,.58),(.27,.33,.23),
              (.43,.39,.36),(.57,.59,.58),(.28,.39,.29),(.68,.64,.56)]
    img=np.ones((N,N,3))*bgcolors[version]
    noise=gaussian_filter(rng.normal(size=(N,N)),N/15)
    noise=noise/(noise.std()+1e-9)
    img+=.035*noise[:,:,None]+.035*y[:,:,None]
    fine=gaussian_filter(rng.normal(size=(N,N)),.7)
    fine=fine/(fine.std()+1e-9)
    medium=gaussian_filter(rng.normal(size=(N,N)),2.6)
    medium/=medium.std()+1e-9
    def blend(mask,col):
        nonlocal img
        mask=np.clip(mask,0,1)
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,img.shape)
        img=img*(1-mask[:,:,None])+col*mask[:,:,None]
    def ellipse(cx,cy,rx,ry,base,texture=.025,shade=.22):
        r=((x-cx)/rx)**2+((y-cy)/ry)**2
        mask=np.clip((1-r)*N/3+.5,0,1)
        z=np.sqrt(np.clip(1-r,0,1))
        light=.72+.28*z-.12*(x-cx)/rx-.08*(y-cy)/ry
        c=np.asarray(base)
        if c.ndim==1: c=np.broadcast_to(c,img.shape).copy()
        c=c*(1-shade+shade*light[:,:,None])+texture*fine[:,:,None]
        blend(mask,c)
        return mask
    def triangle(points,col,soft=.01):
        p=np.asarray(points)
        ds=[]
        for i in range(3):
            a=p[i]; b=p[(i+1)%3]
            ds.append(((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/(np.linalg.norm(b-a)+1e-9))
        ds=np.array(ds)
        inside=np.maximum(np.min(ds,axis=0),np.min(-ds,axis=0))
        mask=np.clip(inside/soft+.5,0,1)
        blend(mask,col)
    def line(x0,y0,x1,y1,col,width=.008):
        vx=x1-x0; vy=y1-y0
        t=np.clip(((x-x0)*vx+(y-y0)*vy)/(vx*vx+vy*vy),0,1)
        dist=np.sqrt((x-x0-t*vx)**2+(y-y0-t*vy)**2)
        blend(np.clip((width-dist)*N/2+.5,0,1),col)
    if cat:
        coats={2:np.array([.77,.71,.62]),4:np.array([.76,.73,.68]),
               5:np.array([.85,.83,.79]),6:np.array([.76,.69,.56])}
        coat=coats[breed].copy()
        if breed==4:
            coat=[np.array([.79,.77,.73]),np.array([.47,.48,.49]),np.array([.72,.47,.25]),np.array([.85,.82,.76])][version%4]
        point=np.array([.22,.18,.16]) if breed in [2,6] else np.array([.38,.39,.40])
        hw=.43 if breed==6 else (.57 if breed==4 else .50)
        hh=.47 if breed==4 else .43
        cy=-.15
        # Chest and neck, with long-fur boundary modulation.
        rr=(x/.56)**2+((y-.71)/.76)**2
        boundary=.025*medium if long else .004*medium
        mask=np.clip((1-rr+boundary)*N/3,0,1)
        body=coat*(.78+.17*np.clip(1-rr,0,1))[:,:,None]
        body+=((.04 if long else .02)*fine)[:,:,None]
        if breed in [2,5]: body=.75*body+.25*np.array([.95,.93,.88])
        blend(mask,body)
        # Pointed ears, behind the rounded head.
        etop=-.88 if breed==6 else (-.76 if breed!=4 else -.65)
        for s in [-1,1]:
            triangle([(s*hw*.22,cy-.24),(s*hw*.94,cy-.10),(s*hw*.82,etop)],point if breed!=4 else coat*.78)
            triangle([(s*hw*.42,cy-.24),(s*hw*.77,cy-.17),(s*hw*.78,etop+.09)],point*.65+np.array([.10,.055,.055]))
        r=(x/hw)**2+((y-cy)/hh)**2
        z=np.sqrt(np.clip(1-r,0,1))
        fur=(.022*medium+.022*fine) if long else .014*fine
        head=coat*(.70+.30*z-.10*x/hw-.06*(y-cy)/hh)[:,:,None]+fur[:,:,None]
        if breed in [2,6]:
            maskpoint=np.exp(-((x/(hw*.88))**4+((y-cy-.04)/(hh*.76))**4))
            head=head*(1-.90*maskpoint[:,:,None])+point*.90*maskpoint[:,:,None]
        elif breed==5:
            m=np.clip((np.abs(x)-(.045+.35*(y-cy+.2)))*14,0,1)
            head=head*(1-.72*m[:,:,None])+point*.72*m[:,:,None]
        rim=.025*medium if long else .004*medium
        blend(np.clip((1-r+rim)*N/3,0,1),head)
        # Muzzle, cheeks and nose.
        muzzle=(coat*.95 if breed not in [2,6] else point*1.4)
        for s in [-1,1]:
            ellipse(s*.085,cy+.19,.13,.10,muzzle,.015,.28)
        eye_y=cy-.025
        eye_x=.215 if breed==4 else .205
        for s in [-1,1]:
            ex=s*eye_x
            ellipse(ex,eye_y,.122,.072,[.075,.065,.06],0,.1)
            eye=np.array([.34,.55,.65]) if breed!=4 else np.array([.65,.51,.21])
            ellipse(ex,eye_y,.092,.057,eye,.006,.12)
            ellipse(ex-.006,eye_y,.018 if version%2==0 else .027,.052,[.018,.018,.018],0,0)
            ellipse(ex-.025,eye_y-.02,.015,.014,[.94,.96,.97],0,0)
        nose_y=cy+.17 if breed==4 else cy+.205
        triangle([(-.065,nose_y),(.065,nose_y),(0,nose_y+.054)],
                 [.30,.21,.20] if breed in [2,6] else [.51,.31,.32],.006)
        line(0,nose_y+.04,0,nose_y+.10,[.18,.13,.12],.006)
        for s in [-1,1]:
            line(0,nose_y+.10,s*.08,nose_y+.115,[.22,.18,.16],.005)
            for t in range(3):
                line(s*.12,cy+.22+t*.025,s*(.52+.025*t),cy+.18+.085*t,[.78,.75,.71],.003)
    else:
        coats={0:np.array([.85,.82,.76]),1:np.array([.55,.39,.25]),
               3:np.array([.61,.38,.20]),7:np.array([.22,.23,.24])}
        coat=coats[breed].copy()
        if breed==1:
            coat=[coat,np.array([.43,.43,.42]),np.array([.72,.65,.53]),np.array([.33,.28,.24])][version%4]
        if breed==7 and version%4==2: coat=np.array([.39,.27,.18])
        hw=.53 if breed in [0,7] else .49
        cy=-.16; hh=.48
        ellipse(0,.76,.57,.87,coat,.02,.35)
        # White chest stripe.
        ellipse(-.015,.72,.30,.60,[.84,.82,.77],.025,.30)
        for s in [-1,1]:
            earcol=coat*.7
            if breed==0: earcol=np.array([.42,.31,.23])
            triangle([(s*.27,-.49),(s*.69,-.52),(s*.49,-.08)],earcol,.013)
            if breed in [1,7]:
                triangle([(s*.32,-.46),(s*.49,-.74),(s*.61,-.34)],coat*.76,.012)
                triangle([(s*.43,-.62),(s*.61,-.34),(s*.38,-.42)],coat*.51,.010)
        r=(x/hw)**2+((y-cy)/hh)**2
        z=np.sqrt(np.clip(1-r,0,1))
        head=coat*(.65+.34*z-.14*x/hw-.07*(y-cy)/hh)[:,:,None]+.018*fine[:,:,None]
        if breed==0:
            patch=np.exp(-(((x+.24)/.21)**4+((y-cy+.03)/.30)**4))
            head=head*(1-patch[:,:,None])+np.array([.34,.24,.17])*patch[:,:,None]
        if breed in [1,3,7]:
            width=.035+.10*np.clip(y-cy+.20,0,1)
            white=np.exp(-(x/(width+1e-6))**4)
            head=head*(1-white[:,:,None])+np.array([.83,.81,.75])*white[:,:,None]
        blend(np.clip((1-r)*N/3,0,1),head)
        if breed==3:
            ellipse(0,cy+.22,.31,.235,[.17,.14,.12],.015,.35)
        for s in [-1,1]:
            ex=s*.225; ey=cy-.005
            ellipse(ex,ey-.035,.15,.10,coat*.78,.012,.18)
            ellipse(ex,ey,.096,.060,[.08,.062,.045],0,.08)
            ellipse(ex,ey,.052,.050,[.23,.15,.082],0,.1)
            ellipse(ex,ey,.029,.039,[.018,.016,.014],0,0)
            ellipse(ex-.017,ey-.018,.013,.013,[.86,.88,.89],0,0)
        muzzle=np.array([.74,.71,.65]) if breed!=3 else np.array([.36,.31,.25])
        if breed==0: muzzle=np.array([.83,.77,.71])
        for s in [-1,1]:
            ellipse(s*.13,cy+.25,.19,.15,muzzle,.018,.4)
            line(s*.025,cy+.31,s*.19,cy+.35,[.19,.15,.13],.009)
        ellipse(0,cy+.175,.145,.092,[.085,.075,.070],.009,.25)
        ellipse(-.048,cy+.16,.033,.022,[.025,.024,.024],0,0)
        ellipse(.048,cy+.16,.033,.022,[.025,.024,.024],0,0)
        ellipse(-.032,cy+.13,.055,.013,[.23,.23,.22],0,0)
        line(0,cy+.25,0,cy+.32,[.12,.10,.09],.008)
        for s in [-1,1]:
            for t in range(3):
                ellipse(s*(.10+.035*t),cy+.235+.015*(t%2),.008,.008,[.23,.20,.17],0,0)
    img=gaussian_filter(np.clip(img,0,1),(0.6,0.6,0))
    img=zoom(img,(64/N,64/N,1),order=1)
    return np.clip(img,0,1).transpose(2,0,1)*4-2
'''
Path("/work/fixed_renderer.py").write_text(code)
exec(code)
images=np.stack([render(b,v) for v in range(8) for b in range(8)])
np.save("/work/fixed_portraits.npy",images.astype(np.float32).reshape(64,-1))
np.save("/work/portraits_first16.npy",images[:16].astype(np.float32).reshape(16,-1))
print("Fixed probe set:",images.shape,"range",images.min(),images.max())
print("Order: version 0 breeds 0..7, version 1 breeds 0..7, ..., version 7 breeds 0..7.")
