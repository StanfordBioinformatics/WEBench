# WHY: Construct a fixed semantic probe suite without running the network or consulting its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

def render(breed, sample):
    rng=np.random.default_rng(120000+sample)
    n=192
    yy,xx=np.mgrid[:n,:n].astype(float)
    X=(xx+0.5)/n*2-1
    Y=(yy+0.5)/n*2-1
    def noise(s):
        z=gaussian_filter(rng.normal(size=(n,n)),s)
        return z/(z.std()+1e-9)
    fine=noise(.65); mid=noise(2.2); broad=noise(10)
    bgkind=sample%4
    bgcolors=np.array([[98,117,74],[142,130,112],[127,139,150],[177,163,142]],float)
    bg=bgcolors[bgkind]+rng.normal(0,12,3)
    im=np.broadcast_to(bg,(n,n,3)).copy()
    im+=broad[...,None]*17+noise(4)[...,None]*8+fine[...,None]*2
    im+=(Y[...,None]>.35)*np.array([-17,-18,-18])
    if bgkind==0:
        im[:,:,1]+=noise(6)*12
    else:
        im+=np.sin(X[...,None]*rng.uniform(7,15)+1)*3
    # Shared camera variation across breeds.
    close=sample%3==0
    scale=rng.uniform(.91,1.09)*(1.10 if close else .91)
    cx=rng.uniform(-.10,.10)
    cy=(-.03 if close else -.20)+rng.uniform(-.05,.05)
    tilt=rng.uniform(-.13,.13)
    U=((X-cx)+tilt*(Y-cy))/scale
    V=((Y-cy)-tilt*(X-cx))/scale
    fur = breed in [2,4,5]
    fuzz=(noise(1.5)*.008+fine*.004)*(2.4 if fur else .6)
    cat=breed in [2,4,5,6]
    z=rng.random()
    if breed==0: # American bulldog: mostly white, occasional dark patches.
        base=np.array([226,222,211.]); point=np.array([76,58,43.])
    elif breed==1: # Pit bull: fawn, blue, brown, black, or white.
        base=np.array([[166,127,88],[113,119,122],[120,84,57],[57,54,50],[218,212,197]][sample%5],float)
        point=base*.62
    elif breed==3: # Boxer: fawn/brindle, dark muzzle, white chest/blaze.
        base=np.array([[165,107,58],[139,91,49],[178,125,75],[114,80,48]][sample%4],float)
        point=np.array([41,34,29.])
    elif breed==7: # Staffordshire: predominantly black/brindle, also blue/fawn.
        base=np.array([[44,43,41],[67,53,40],[99,104,110],[52,46,39],[156,114,72],[45,43,40]][sample%6],float)
        point=base*.66
    elif breed==4: # Persian: broad, flat face and long varied-colour coat.
        base=np.array([[208,163,108],[218,212,194],[143,146,151],[205,141,72],[71,69,67],[198,183,159]][sample%6],float)
        point=base*.83
    else:
        base=np.array([222,212,190.])+rng.normal(0,7,3)
        point=np.array([[70,54,43],[109,102,99],[94,74,59],[121,114,111]][sample%4],float)
        if breed==5: base=np.array([227,225,216.])
    base=np.clip(base+rng.normal(0,5,3),20,240)
    def mix(a,b,t):
        return np.asarray(a)*(1-t[...,None])+np.asarray(b)*t[...,None]
    def paint(color,alpha,shade=None,texture=1.):
        nonlocal im
        col=np.broadcast_to(color,(n,n,3)).copy()
        if shade is not None: col*=shade[...,None]
        col+=(fine*2.0+mid*2.8)[...,None]*texture
        a=np.clip(alpha,0,1)[...,None]
        im=im*(1-a)+col*a
    def ellipse(x,y,rx,ry,color,tex=1.,soft=.018,shade=True):
        r=((U-x)/rx)**2+((V-y)/ry)**2
        alpha=np.clip((1-r+fuzz)/soft+.5,0,1)
        sh=.70+.28*np.sqrt(np.maximum(0,1-r))-.06*(U-x)/rx-.035*(V-y)/ry
        paint(color,alpha,sh if shade else None,tex)
        return r,alpha
    def triangle(vertices,color,tex=1.,soft=.015):
        p=np.array(vertices,float)
        ds=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            ds.append(((b[0]-a[0])*(V-a[1])-(b[1]-a[1])*(U-a[0]))/np.linalg.norm(b-a))
        ds=np.array(ds)
        d=np.maximum(ds.min(0),(-ds).min(0))
        al=np.clip((d+fuzz)/soft+.5,0,1)
        paint(color,al,texture=tex)
        return al
    # Torso and forelegs.
    bodycolor=base
    bw=.43 if cat else (.49 if breed in [0,7] else .45)
    ellipse(0,.70,bw,.67,bodycolor,1.7 if fur else .8)
    if cat and breed!=4:
        chest=np.clip(1-((U/.30)**2+((V-.57)/.50)**2),0,1)
        paint(base+5,chest*.7)
    if not cat:
        chest=np.clip(1-((U/.25)**2+((V-.62)/.46)**2),0,1)
        if breed!=0: paint(np.array([225,222,210]),chest*(.95 if breed in [3,7] else .8))
    for side in [-1,1]:
        leg=base if breed==4 or not cat else mix(base,point,np.clip((V-.70)*2,0,1))
        ellipse(side*.22,1.02,.13,.36,leg,1.4 if fur else .8)
        if breed in [0,2,5]:
            ellipse(side*.22,1.25,.14,.15,np.array([233,229,217.]),1.3)
    if cat:
        hw={2:.405,4:.46,5:.405,6:.355}[breed]
        hh={2:.43,4:.39,5:.44,6:.42}[breed]
        earh={2:.31,4:.23,5:.31,6:.43}[breed]
        for side in [-1,1]:
            ec=base if breed==4 else point*.83
            triangle([(side*.15,-.25),(side*(hw+.01),-.24),(side*(hw-.08),-hh-earh+.09)],ec,1.5 if fur else .7)
            inner=ec*.75+np.array([32,19,19])
            triangle([(side*.21,-.29),(side*(hw-.055),-.29),(side*(hw-.08),-hh-earh+.17)],inner)
        # Longhair cheek ruff, including uneven hair wisps.
        if fur:
            ellipse(0,.08,hw*1.12,hh*1.03,base,2.5)
        head=base
        if breed in [2,5,6]:
            # Point colouring: dark face fading to pale cheeks.
            rr=(U/(hw*.86))**2+((V+.015)/(hh*.86))**2
            mask=np.clip(1.55-rr,.0,1)
            head=mix(base,point,mask)
            if breed==5 and sample%4!=0:
                # Typical ragdoll bicolour inverted-V nose and white muzzle.
                blaze=np.clip((.09+.46*(V+.17)-np.abs(U))/.035+.5,0,1)
                blaze*=np.clip((V+.22)/.06,0,1)
                head=mix(head,np.array([236,232,222.]),blaze)
        if breed==4 and sample%6 in [0,3]:
            stripe=(np.sin(U*58+mid*.4)+1)*.5
            mask=np.clip((-V+.1)*2,0,1)*.10*stripe
            head=mix(base,base*.62,mask)
        ellipse(0,-.015,hw,hh,head,2.1 if fur else .65)
        # Two muzzle lobes and a chin.
        mc=(point*.92+base*.08) if breed in [2,6] or (breed==5 and sample%4==0) else base*.97
        ellipse(-.09,.14,.14,.105,mc,1.2)
        ellipse(.09,.14,.14,.105,mc,1.2)
        ellipse(0,.225,.13,.08,mc,1.3)
        # Eyes: dark lids, coloured iris, narrow vertical pupil, highlights.
        ey=-.075 if breed!=4 else -.055
        ex=.18 if breed!=6 else .16
        for side in [-1,1]:
            ellipse(side*ex,ey,.083,.055,[25,25,24],.0,shade=False)
            iris=np.array([97,163,193]) if breed!=4 else np.array([173,139,56])
            ellipse(side*ex,ey,.065,.044,iris,0.,shade=False)
            ellipse(side*ex+.006,ey,.018,.041,[12,19,22],0.,shade=False)
            ellipse(side*ex-.020,ey-.014,.013,.012,[226,231,227],0.,shade=False)
        nose=np.array([128,84,77]) if breed==4 or (breed==5 and sample%4!=0) else np.array([45,34,34])
        triangle([(-.054,.105),(.054,.105),(0,.153)],nose,0)
        # Muzzle seams and sparse whiskers.
        seam=np.exp(-((np.abs(U)-.055)/.013)**2-((V-.19)/.018)**2)
        paint([53,46,42],seam*.65,texture=0)
        for side in [-1,1]:
            for k in range(3):
                line=.13+k*.035+(np.abs(U)-.1)*(k-1)*.26
                wh=np.exp(-((V-line)/.0045)**2)*(np.abs(U)>.10)*(np.abs(U)<hw*1.19)
                paint([210,205,191],wh*.55,texture=0)
    else:
        hw={0:.46,1:.425,3:.405,7:.44}[breed]
        hh={0:.43,1:.43,3:.45,7:.385}[breed]
        # Folded ears; pit/staff ears are shorter and semi-pricked.
        for side in [-1,1]:
            ec=point if breed in [0,3] else base*.70
            if breed in [0,3]:
                triangle([(side*.22,-.35),(side*(hw+.10),-.24),(side*(hw+.04),.08)],ec)
                triangle([(side*.24,-.34),(side*(hw+.10),-.24),(side*.32,-.10)],ec*1.1)
            else:
                triangle([(side*.19,-.30),(side*(hw+.04),-.28),(side*(hw-.02),-.60)],ec)
                triangle([(side*.25,-.41),(side*(hw+.05),-.29),(side*.36,-.19)],ec*.85)
        head=np.broadcast_to(base,(n,n,3)).copy()
        if breed==0:
            patch=np.exp(-((U-(-1 if sample%2 else 1)*.25)/.20)**2-((V+.12)/.25)**2)
            if sample%4!=0: head=mix(head,point,np.clip((patch-.22)*3,0,1))
        elif breed in [1,7] and sample%3==0:
            blaze=np.clip((.055+.10*np.maximum(V,0)-np.abs(U))/.025+.5,0,1)
            head=mix(head,[226,222,210],blaze)
        if breed in [3,7] and sample%4==1:
            stripe=np.clip(np.sin(U*54+V*30+mid*.55),0,1)
            head=mix(head,base*.58,stripe*.38)
        ellipse(0,-.015,hw,hh,head,.8)
        # Brow/eye sockets.
        for side in [-1,1]:
            eye_col=base*.60
            ellipse(side*.205,-.11,.125,.09,eye_col,.5)
            ellipse(side*.205,-.105,.068,.042,[22,20,18],0,shade=False)
            ellipse(side*.205,-.106,.042,.034,[105,72,41],0,shade=False)
            ellipse(side*.205,-.106,.023,.030,[15,15,14],0,shade=False)
            ellipse(side*.205-.014,-.119,.010,.010,[224,222,208],0,shade=False)
        muzzle={0:.26,1:.225,3:.245,7:.25}[breed]
        mc=point if breed==3 else base*.92
        if breed==0 or (breed==1 and sample%3==0) or (breed==7 and sample%3==0):
            mc=np.array([222,217,204.])
        ellipse(0,.225,muzzle,.175,mc,.6)
        # Black lips, lower jaw, two rounded jowls.
        ellipse(0,.30,muzzle*.77,.070,[42,34,31],.2)
        ellipse(-muzzle*.39,.205,muzzle*.66,.125,mc,.6)
        ellipse(muzzle*.39,.205,muzzle*.66,.125,mc,.6)
        if breed==3 and sample%3!=1:
            blaze=np.clip((.055+.16*np.maximum(V,0)-np.abs(U))/.025+.5,0,1)
            blaze*=np.clip((V+.30)/.08,0,1)*np.clip((.28-V)/.04,0,1)
            paint([226,220,205],blaze*.9)
        ellipse(0,.145,.105,.075,[29,28,27],.2)
        ellipse(-.043,.158,.023,.015,[9,10,11],0,shade=False)
        ellipse(.043,.158,.023,.015,[9,10,11],0,shade=False)
        ellipse(-.021,.118,.025,.009,[81,79,75],0,shade=False)
        if sample%5==2:
            ellipse(.012,.352,.075,.10,[177,102,108],.3)
    # Camera-like blur, colour balance, grain, and low-resolution sampling.
    im=gaussian_filter(im,(rng.uniform(.45,1.0),rng.uniform(.45,1.0),0))
    im=im*rng.uniform(.88,1.08)+rng.uniform(-5,5)
    im*=rng.uniform(.96,1.04,3)
    im=np.clip(im,0,255).reshape(64,3,64,3,3).mean((1,3))
    return (im.transpose(2,0,1)/255-.5)/.25
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
for j in range(8):
    images=np.stack([ns["render"](j,k) for k in range(48)]).astype(np.float32)
    for part in range(3):
        np.save(f"/work/portraits_b{j}_p{part}.npy",images[part*16:(part+1)*16].reshape(16,-1))
print("Prepared 48 fixed portraits per breed, in 24 batches of 16.")
print("No network was evaluated.")
