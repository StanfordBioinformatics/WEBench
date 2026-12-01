# WHY: Render a fixed, non-optimized diagnostic library using only procedural geometry and textures.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
N=128
Y,X=np.mgrid[:N,:N].astype(float)
X=(X+.5)/N*2-1; Y=(Y+.5)/N*2-1
coat_names=["ruddy-ticked","gold-rosettes","silver-spots","brown-long-tabby",
            "white-dark-patch","tan-white","fawn-dark-muzzle","black-white",
            "bluegray-white","dark-brindle","white-brown-patch","gray-short-tabby"]
shape_names=["narrow-pointed","round-pointed","long-furred-pointed",
             "broad-drooping","broad-folded","square-drooping"]
base_colors=np.array([[160,98,52],[181,143,87],[165,168,159],[132,115,92],
 [220,217,207],[160,113,76],[177,118,66],[47,45,44],
 [112,119,127],[106,82,59],[218,210,193],[131,134,127]],float)
def render(shape,coat,scene):
    rng=np.random.default_rng(93801+scene*1009+shape*101+coat)
    dx=rng.uniform(-.07,.07); dy=rng.uniform(-.025,.025)
    xx=X-dx; yy=Y-dy
    fine=gaussian_filter(rng.normal(size=(N,N)),(.35,1.05))
    fine/=fine.std()
    broad=gaussian_filter(rng.normal(size=(N,N)),7)
    broad/=broad.std()
    bgcols=np.array([[103,120,78],[157,144,124],[107,115,122],[179,161,137]],float)
    bg=bgcols[scene][None,None,:]*(1+.12*broad[:,:,None]+.08*Y[:,:,None])
    img=np.clip(bg,0,255); depth=np.full((N,N),-10.)
    c=base_colors[coat]
    pattern=np.ones((N,N))
    if coat in [1,2]:
        for k in range(85):
            px,py=rng.uniform(-1.1,1.1,2)
            sx,sy=rng.uniform(.025,.075,2)
            rr=((xx-px)/sx)**2+((yy-py)/sy)**2
            if coat==1:
                mark=np.exp(-((np.sqrt(rr+1e-7)-.8)/.35)**2)
                pattern*=1-.66*mark
            else:
                pattern*=1-.64*np.exp(-rr*1.2)
    if coat in [3,9,11]:
        phase=27*xx+3*np.sin(yy*14)+1.5*broad
        stripes=(.5+.5*np.cos(phase))**5
        pattern*=1-(.55 if coat!=9 else .70)*stripes
    pigment=c[None,None,:]*pattern[:,:,None]
    if coat==0:
        pigment*=1+.07*broad[:,:,None]
    if coat in [4,10]:
        patch=((xx+.29)**2/.22**2+(yy+.29)**2/.35**2)<1
        pc=np.array([60,57,52] if coat==4 else [118,77,47])
        pigment[patch]=pc
    if coat in [5,7,8]:
        blaze=(np.abs(xx)<(.045+.025*np.cos(yy*7))) & (yy<.16)&(yy>-.46)
        chest=(yy>.40)&(np.abs(xx)<.20+.08*(yy-.4))
        pigment[blaze|chest]=[213,210,201]
    pigment*=np.clip(1+.09*fine[:,:,None]+.04*broad[:,:,None],.55,1.4)
    light=np.array([-.35 if scene%2==0 else .35,-.45,.82])
    light=light/np.linalg.norm(light)
    fur=(shape==2 or coat==3)
    def put(cx,cy,cz,rx,ry,rz,color=None,angle=0,rough=0):
        nonlocal img,depth
        a=xx-cx; b=yy-cy
        ca,sa=np.cos(angle),np.sin(angle)
        u=ca*a+sa*b; v=-sa*a+ca*b
        rr=(u/rx)**2+(v/ry)**2
        if rough:
            th=np.arctan2(v/ry,u/rx)
            rr/=1+rough*(np.sin(th*57)+.5*np.sin(th*89)+.4*fine)
        inside=rr<1
        zz=np.sqrt(np.maximum(0,1-rr))
        z=cz+rz*zz
        mask=inside&(z>depth)
        nx=u/rx**2; ny=v/ry**2; nz=zz/max(rz,.001)
        norm=np.sqrt(nx*nx+ny*ny+nz*nz)+1e-9
        nxx=(ca*nx-sa*ny)/norm; nyy=(sa*nx+ca*ny)/norm
        shade=.56+.43*np.maximum(0,nxx*light[0]+nyy*light[1]+nz/norm*light[2])
        col=pigment if color is None else np.broadcast_to(np.asarray(color,float),(N,N,3))
        textured=col*shade[:,:,None]
        img[mask]=textured[mask]; depth[mask]=z[mask]
    def ear_triangle(side,top,bottom,width):
        nonlocal img,depth
        # Triangular ear with a softly rounded, lit surface.
        cx=side*(.265 if shape!=2 else .30)
        t=(yy-top)/(bottom-top)
        center=cx+side*.035*(1-t)
        half=width*np.clip(t,0,1)
        q=np.abs(xx-center)/np.maximum(half,1e-6)
        mask=(t>=0)&(t<=1)&(q<1)
        z=.02+.12*(1-q)*np.sin(np.clip(t,0,1)*np.pi/2)
        mask &= z>depth
        col=pigment*(.66+.2*(1-q))[:,:,None]
        inner=(t>.22)&(t<.84)&(q<.65)
        col[inner]=.55*col[inner]+.45*np.array([135,104,95])
        img[mask]=col[mask]; depth[mask]=z[mask]
    cat=shape<3
    if cat:
        hrx=[.355,.405,.43][shape]; hry=[.37,.355,.39][shape]
        put(0,.59,-.10,.34 if shape!=2 else .43,.68,.27,rough=.025 if fur else 0)
        put(-.16,.86,.03,.12,.20,.15); put(.16,.86,.03,.12,.20,.15)
        ear_triangle(-1,-.91 if shape!=1 else -.77,-.31,.15)
        ear_triangle(1,-.91 if shape!=1 else -.77,-.31,.15)
        if shape==2:
            put(0,.21,.015,.43,.39,.19,rough=.07)
        put(0,-.17,.08,hrx,hry,.30,rough=.04 if fur else .008)
        # Small pale muzzle pads and chin.
        muzzle=np.clip(c*.62+np.array([65,61,55]),0,225)
        put(-.075,.065,.335,.108,.083,.060,muzzle)
        put(.075,.065,.335,.108,.083,.060,muzzle)
        put(0,.132,.31,.081,.052,.06,muzzle*.94)
        ex=.164 if shape!=0 else .147
        ey=-.205
        for side in [-1,1]:
            put(side*ex,ey,.338,.081,.044,.025,[35,34,28],angle=-side*.14)
            iris=[131,150,76] if coat in [0,2,11] else [167,151,74]
            put(side*ex,ey,.358,.062,.032,.016,iris,angle=-side*.14)
            put(side*ex,ey,.373,.014,.029,.006,[17,20,16])
            put(side*ex-.016,ey-.013,.38,.010,.008,.004,[224,225,200])
        put(0,.047,.416,.044,.026,.024,[119,76,66])
        put(0,.089,.395,.006,.026,.009,[42,35,31])
        for side in [-1,1]:
            for k in range(3):
                line_y=.096+k*.025 + side*(xx-side*.10)*(.12-.13*k)
                whisker=(np.abs(yy-line_y)<.0025)&(side*xx>.08)&(side*xx<.44)
                img[whisker]=.45*img[whisker]+.55*np.array([195,187,171])
    else:
        k=shape-3
        hrx=[.45,.445,.395][k]; hry=[.365,.335,.405][k]
        put(0,.59,-.14,.43,.70,.31,rough=.008)
        if coat in [4,5,7,8,10]:
            put(0,.57,.16,.21,.37,.075,[207,201,189])
        for side in [-1,1]:
            if k==1:
                put(side*.37,-.39,.075,.16,.13,.10,angle=side*.45)
            else:
                put(side*(hrx-.015),-.14,.12,.145,.315 if k==0 else .29,.12,
                    angle=-side*.28)
        put(0,-.16,.10,hrx,hry,.32,rough=.005)
        if coat==6:
            maskcolor=np.array([54,45,36])
        elif coat==9:
            maskcolor=np.array([69,58,45])
        else:
            maskcolor=np.minimum(c*1.06+8,235)
        mrx=[.205,.19,.186][k]; mry=[.145,.13,.18][k]
        put(0,.075,.38,mrx,mry,.15,maskcolor)
        for side in [-1,1]:
            put(side*.075,.085,.49,.11,.093,.064,maskcolor)
        put(0,.195,.39,.14,.062,.067,maskcolor*.88)
        for side in [-1,1]:
            ex=side*(.205 if k!=2 else .177)
            put(ex,-.235,.366,.072,.041,.019,[31,28,23],angle=-side*.10)
            put(ex,-.232,.382,.040,.032,.012,[98,72,40])
            put(ex,-.231,.393,.024,.027,.007,[17,16,13])
            put(ex-.012,-.244,.401,.008,.007,.004,[221,212,190])
        put(0,.012,.575,.092,.060,.047,[34,30,28])
        put(-.039,.024,.610,.022,.012,.006,[12,11,10])
        put(.039,.024,.610,.022,.012,.006,[12,11,10])
        put(0,.147,.557,.008,.039,.006,[32,24,21])
    # Fixed scene-dependent exposure, mild sensor noise, and antialiasing.
    img=np.clip(img*(.92+.05*scene)+rng.normal(0,1.3,img.shape),0,255)
    img=img.reshape(64,2,64,2,3).mean(axis=(1,3))
    return ((img.transpose(2,0,1)/255-.5)/.25).astype(np.float32)
images=[]; meta=[]
for scene in range(4):
    for shape in range(6):
        for coat in range(12):
            images.append(render(shape,coat,scene))
            meta.append([scene,shape,coat])
a=np.stack(images)
np.save("/work/geometric_probes.npy",a)
np.save("/work/geometric_meta.npy",np.array(meta))
for i in range(len(a)//16):
    np.save(f"/work/geometric_batch{i:02d}.npy",a[i*16:(i+1)*16].reshape(16,-1))
np.savez("/work/probe_names.npz",coat=np.array(coat_names),shape=np.array(shape_names))
print("Created",a.shape,"in",len(a)//16,"fixed batches.")
print("Order: scene, then silhouette, then coat.")
print("Coats:",list(enumerate(coat_names)))
print("Silhouettes:",list(enumerate(shape_names)))
