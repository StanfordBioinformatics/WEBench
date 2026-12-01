# WHY: Render a pre-specified unlabelled geometry-by-coat diagnostic grid; no network is evaluated or optimized.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(90517)
y,x=np.mgrid[-1:1:64j,-1:1:64j]
coat_names=["solid_russet","gold_spotted","silver_spotted","brown_tabby",
            "cream","black_white","black_tan","solid_gold"]
shape_names=["narrow_pointed","broad_pointed_ruff","large_upright_ears",
             "wide_pendant_ears","round_ruff","narrow_long_fringe"]
def norm(a):
    return a/(a.std()+1e-12)
def ellipse(cx,cy,wx,wy,soft=.04):
    r=((x-cx)/wx)**2+((y-cy)/wy)**2
    return np.clip((1-r)/soft+.5,0,1)
def blend(im,color,alpha):
    if np.ndim(color)==1: color=np.asarray(color)[None,None,:]
    return im*(1-alpha[:,:,None])+color*alpha[:,:,None]
def triangle(vertices):
    vs=np.asarray(vertices)
    cr=[]
    for i in range(3):
        p,q=vs[i],vs[(i+1)%3]
        cr.append((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))
    cr=np.stack(cr)
    return gaussian_filter(((cr.min(axis=0)>=0)|(cr.max(axis=0)<=0)).astype(float),.35)
images=[]; meta=[]
for rep in range(2):
    low=norm(gaussian_filter(rng.normal(size=(64,64)),4))
    mid=norm(gaussian_filter(rng.normal(size=(64,64)),1.7))
    fine=norm(gaussian_filter(rng.normal(size=(64,64)),.65))
    fibers=norm(gaussian_filter(rng.normal(size=(64,64)),(2.7,.6)))
    spot=gaussian_filter((mid>.72).astype(float),.45)
    stripe=(.5+.5*np.sin(21*x+2.8*np.sin(5*y)+.4*low))**5
    bgn=norm(gaussian_filter(rng.normal(size=(64,64)),3))
    for sh in range(6):
        long=sh in (1,4,5)
        widths=[.43,.54,.41,.54,.57,.45]
        heights=[.57,.61,.52,.52,.56,.57]
        wx,wy=widths[sh],heights[sh]
        cy=-.13
        rad=(x/wx)**2+((y-cy)/wy)**2
        if long: rad+=.08*fine+.055*low
        head=np.clip((1-rad)/.10+.5,0,1)
        body=ellipse(0,.92,.58 if sh!=4 else .67,.68,.09)
        for coat in range(8):
            bases=np.array([[.57,.32,.18],[.65,.51,.31],[.59,.61,.61],[.43,.39,.33],
                            [.82,.76,.63],[.83,.82,.78],[.56,.37,.20],[.72,.54,.30]])
            base=bases[coat]
            tex=.025*fine+.025*low+(.035*fibers if long else 0)
            rgb=base[None,None,:]+tex[:,:,None]
            if coat in (1,2):
                rgb-=spot[:,:,None]*np.array([.31,.29,.24])[None,None,:]
            if coat==3:
                rgb-=.21*stripe[:,:,None]
            if coat==5:
                patch=np.clip((np.abs(x)-.13)*5,0,1)*np.clip((.32-y)*3,0,1)
                rgb=rgb*(1-.85*patch[:,:,None])
            if coat==6:
                dark=np.clip((y-.34)*5,0,1)
                rgb=rgb*(1-dark[:,:,None])+np.array([.12,.13,.14])[None,None,:]*dark[:,:,None]
            z=np.sqrt(np.clip(1-rad,0,1))
            light=.76+.25*z-.12*x-.055*y
            rgb=np.clip(rgb*light[:,:,None],.015,.98)
            bgbase=np.array([.40,.44,.35]) if rep==0 else np.array([.48,.43,.38])
            im=np.clip(bgbase[None,None,:]+.065*bgn[:,:,None]+.025*y[:,:,None],0,1)
            im=blend(im,rgb*.92,body)
            # Ear geometry is independent of the coat choice.
            ears=np.zeros((64,64))
            inner=np.zeros_like(ears)
            if sh in (0,1,2,4):
                tall=.95 if sh in (0,2) else .83
                outer=.64 if sh==2 else .54
                for sign in (-1,1):
                    ears=np.maximum(ears,triangle([(sign*.20,-.46),(sign*outer,-tall),(sign*.54,-.22)]))
                    inner=np.maximum(inner,triangle([(sign*.29,-.46),(sign*(outer-.04),-tall+.14),(sign*.46,-.30)]))
            else:
                for sign in (-1,1):
                    ears=np.maximum(ears,ellipse(sign*.49,-.06,.20,.49,.12))
            ear_rgb=rgb*.74
            if coat==5: ear_rgb=ear_rgb*.17
            im=blend(im,ear_rgb,ears)
            if sh in (0,1,2,4):
                im=blend(im,base*.60+np.array([.10,.025,.025]),inner*.55)
            im=blend(im,rgb,head)
            # Muzzle, eyes, nose, and mouth are shared geometric primitives.
            muzzley=.12 if sh in (0,1,5) else .17
            muzw=.19 if sh in (0,1) else (.25 if sh==3 else .21)
            muzzle=ellipse(0,muzzley,muzw,.14,.18)*head
            muzzle_rgb=np.minimum(base*.75+.20,.92)
            im=blend(im,muzzle_rgb,muzzle*(.48 if coat not in (5,6) else .80))
            eyex=.205 if sh not in (3,4) else .24
            eyey=-.24
            for sign in (-1,1):
                eyemask=ellipse(sign*eyex,eyey,.080 if sh in (2,3) else .073,
                                .064 if sh in (2,3) else .046,.20)
                im=blend(im,np.array([.075,.055,.035]),eyemask)
                pupil=ellipse(sign*eyex,eyey,.040,.046,.25)
                im=blend(im,np.array([.012,.014,.013]),pupil)
                glint=ellipse(sign*eyex-.013,eyey-.018,.014,.013,.3)
                im=blend(im,np.array([.85,.88,.88]),glint*.8)
            nw=.07 if sh in (0,1) else .095
            nose=triangle([(-nw,muzzley-.055),(nw,muzzley-.055),(0,muzzley+.035)])
            im=blend(im,np.array([.06,.045,.04]),nose)
            mouth=np.exp(-(x/.014)**2)*np.exp(-((y-(muzzley+.060))/.045)**4)
            im=blend(im,np.array([.13,.10,.09]),mouth*.75)
            if sh in (0,1):
                for sign in (-1,1):
                    for slope in (-.18,.12):
                        line=np.exp(-((y-muzzley-.05-slope*(sign*x-.12))/.009)**2)
                        line*=((sign*x>.12)&(sign*x<.40))
                        im=blend(im,np.array([.77,.75,.70]),line*.25)
            im=np.clip(gaussian_filter(im,(.24,.24,0)),0,1)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((rep,sh,coat))
images=np.stack(images)
np.savez("/work/geometry_meta.npz",meta=np.array(meta),coat_names=np.array(coat_names),
         shape_names=np.array(shape_names))
for i in range(0,len(images),16):
    np.save(f"/work/geometry_{i//16:02d}.npy",images[i:i+16].reshape(-1,12288))
print("Prepared",len(images),"fixed geometry/coat probes in",len(images)//16,"batches.")
