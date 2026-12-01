# WHY: Generate an independent, fixed analytic 3-D animal ensemble from breed
# morphology. No network is evaluated and no parameters are fitted to outputs.
import numpy as np
from pathlib import Path

code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
def unit(x):
    return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-12)
def render3(j,seed):
    rng=np.random.default_rng(77191+seed*557)
    cat=j in [2,4,5,6]; longfur=j in [2,4,5]
    yaw=[-.65,-.35,0,.35,.65][seed%5]
    tilt=[-.10,0,.10][(seed//5)%3]
    RY=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    RX=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]])
    R=RX@RY
    span=[2.0,2.5,3.1,2.3][(seed//3)%4]
    center=np.array([rng.uniform(-.12,.12),.16+rng.uniform(-.12,.12),0.])
    U=(X-.5)*span+center[0]; V=(.5-Y)*span+center[1]
    o=np.stack([U,V,np.zeros_like(U)],-1)@R
    d=np.array([0.,0.,1.])@R
    bg=np.array([[.28,.36,.21],[.58,.49,.39],[.68,.68,.63],[.29,.31,.33]])[seed%4]
    n=gaussian_filter(rng.normal(size=(N,N)),8); n/=n.std()
    im=np.clip(bg+.07*n[...,None]+.025*np.sin(X*13+Y*4)[...,None],0,1)
    Z=np.full((N,N),-100.)
    light=unit(np.array([-.5 if seed%2 else .5,.65,1.0]))
    fine=gaussian_filter(rng.normal(size=(N,N)),.5)
    white=np.array([.88,.85,.78]); seal=np.array([.20,.145,.11])
    brown=np.array([.56,.34,.18]); black=np.array([.09,.085,.08]); blue=np.array([.35,.38,.40])
    if j==0: base=white; point=[brown,black][seed%2]
    elif j==1: base=[brown,blue,black,np.array([.69,.55,.40])][seed%4]; point=base*.6
    elif j==2: base=white*.97; point=[seal,blue*.72][seed%2]
    elif j==3: base=[brown,np.array([.67,.42,.21]),np.array([.34,.245,.16])][seed%3]; point=black
    elif j==4: base=[white,np.array([.76,.63,.43]),np.array([.63,.65,.64]),np.array([.25,.24,.23])][seed%4]; point=base*.8
    elif j==5: base=white; point=[seal,np.array([.35,.37,.39]),np.array([.45,.31,.21])][seed%3]
    elif j==6: base=np.array([.78,.70,.56]); point=[seal,seal*.7,np.array([.37,.30,.24])][seed%3]
    else: base=[blue,black,brown,np.array([.23,.21,.19])][seed%4]; point=base*.6
    def coat(p,part="head"):
        c=np.broadcast_to(base,p.shape).copy()
        px,py,pz=p[...,0],p[...,1],p[...,2]
        if part=="head":
            if j in [2,5,6]:
                mask=np.clip((.67-np.sqrt((px/.8)**2+((py-.20)/1.2)**2))/.27,0,1)
                if j==5 and seed%4!=0:
                    blaze=np.clip((.11+.4*np.maximum(.34-py,0)-np.abs(px))/.05,0,1)
                    mask*=1-blaze
                c=c*(1-mask[...,None])+point*mask[...,None]
            if j==0 and seed%4!=0:
                patch=np.clip((1-((px-(-.25 if seed%2 else .25))/.30)**2-((py-.32)/.4)**2)*5,0,1)
                c=c*(1-patch[...,None])+point*patch[...,None]
            if j in [1,3,7] and seed%3!=1:
                blaze=np.clip((.055-np.abs(px))/.04,0,1)
                c=c*(1-blaze[...,None])+white*blaze[...,None]
            if j==3:
                mask=np.clip((.35-py)/.32,0,1)
                c=c*(1-mask[...,None])+point*mask[...,None]
        if part=="body" and j in [0,1,2,3,5,7]:
            patch=np.clip((.30-np.abs(px))/.1,0,1)*np.clip((pz-.1)/.15,0,1)
            c=c*(1-patch[...,None])+white*patch[...,None]
        if j in [1,3,7] and seed%4==2:
            stripe=(.5+.5*np.sin(50*px+15*py+3*np.sin(12*py)))**8
            c*=1-.38*stripe[...,None]
        return c
    def sphere(center,radius,color=None,part=None,texture=.025,gloss=0.):
        nonlocal im,Z
        cc=np.asarray(center); rr=np.asarray(radius)
        oc=o-cc
        a=np.sum((d/rr)**2)
        b=2*np.sum(oc*d/rr**2,-1)
        c=np.sum((oc/rr)**2,-1)-1
        disc=b*b-4*a*c
        t=(-b+np.sqrt(np.maximum(disc,0)))/(2*a)
        p=o+t[...,None]*d
        norm=unit((p-cc)/rr**2)@R.T
        ok=(disc>=0)&(t>Z)
        col=coat(p,part) if part is not None else np.broadcast_to(np.asarray(color),p.shape).copy()
        lam=.40+.55*np.maximum(0,np.sum(norm*light,-1))+.12*np.maximum(norm[...,2],0)
        freq=70 if longfur and part else 140
        angle=np.arctan2(p[...,0],p[...,1]-.20)
        fibers=.5*np.sin(freq*angle+5*p[...,2]+2*np.sin(15*p[...,1]))
        fibers+=.3*np.sin((freq*1.63)*angle+13*p[...,1]+2*np.sin(19*p[...,2]))
        fibers+=.3*fine
        col=col*lam[...,None]+texture*fibers[...,None]
        if gloss:
            half=unit(light+np.array([0,0,1.]))
            sp=np.maximum(0,np.sum(norm*half,-1))**35
            col+=gloss*sp[...,None]
        im[ok]=np.clip(col[ok],0,1); Z[ok]=t[ok]
    def tri(vertices,color):
        nonlocal im,Z
        a,b,c=np.asarray(vertices,float)
        normal=np.cross(b-a,c-a)
        denom=normal@d
        if abs(denom)<1e-8:return
        t=np.sum((a-o)*normal,-1)/denom
        p=o+t[...,None]*d
        e0=b-a; e1=c-a; pp=p-a
        aa=e0@e0; bb=e0@e1; cc=e1@e1
        dd=np.sum(pp*e0,-1); ee=np.sum(pp*e1,-1)
        s=(cc*dd-bb*ee)/(aa*cc-bb*bb)
        q=(aa*ee-bb*dd)/(aa*cc-bb*bb)
        ok=(s>=0)&(q>=0)&(s+q<=1)&(t>Z)
        nc=unit(normal)@R.T
        if nc[2]<0:nc=-nc
        lam=.46+.5*max(0,nc@light)
        col=np.clip(np.asarray(color)*lam+.018*fine[...,None],0,1)
        im[ok]=col[ok]; Z[ok]=t[ok]
    def fur(center,radius,part,count=14000):
        nonlocal im
        cc=np.asarray(center); rr=np.asarray(radius)
        n=unit(rng.normal(size=(count,3)))
        p=cc+n*rr
        norm=unit(n/rr)
        normal_cam=norm@R.T
        tangent=unit(np.stack([p[:,0],-.25-np.abs(p[:,1]-.15),np.zeros(count)],-1))
        tangent=unit(tangent-norm*np.sum(tangent*norm,-1)[:,None])
        length=rng.uniform(.035,.13,count) if longfur else rng.uniform(.008,.035,count)
        direction=unit(.5*norm+tangent)
        col=coat(p,part)
        lam=.40+.55*np.maximum(0,normal_cam@light)+.12*np.maximum(normal_cam[:,2],0)
        col=np.clip(col*lam[:,None]+rng.normal(0,.055 if longfur else .025,(count,1)),0,1)
        sums=np.zeros((N*N,3)); mass=np.zeros(N*N)
        for t in np.linspace(0,1,5):
            pp=(p+t*length[:,None]*direction)@R.T
            sx=(pp[:,0]-center_view[0])/span+.5
            sy=.5-(pp[:,1]-center_view[1])/span
            ix=np.floor(sx*N).astype(int); iy=np.floor(sy*N).astype(int)
            valid=(ix>=0)&(ix<N)&(iy>=0)&(iy<N)&(normal_cam[:,2]>.05)
            ids=np.flatnonzero(valid)
            ids=ids[pp[ids,2]>=Z[iy[ids],ix[ids]]-.025]
            flat=iy[ids]*N+ix[ids]
            np.add.at(sums,flat,col[ids])
            np.add.at(mass,flat,1)
        mask=mass>0
        color=np.zeros_like(sums); color[mask]=sums[mask]/mass[mask,None]
        alpha=np.minimum(.65,mass*.16).reshape(N,N,1)
        im=im*(1-alpha)+color.reshape(N,N,3)*alpha
    center_view=center.copy()
    # Torso, legs, neck.
    sphere((0,-1.0,-.16),(.59 if cat else .73,1.05,.43),part="body",texture=.06 if longfur else .025)
    for side in [-1,1]:
        sphere((side*.29,-1.43,.13),(.12 if cat else .18,.70,.18),part="body")
    sphere((0,-.47,.00),(.40 if cat else .50,.55,.42),part="body",texture=.05)
    # Anatomical ears: upright feline triangles, canine folds or cropped ears.
    for side in [-1,1]:
        if cat:
            tip=1.02 if j!=4 else .88
            if j==6: tip=1.16
            verts=[(side*.13,.60,.02),(side*.56,.49,-.02),(side*.49,tip,-.08)]
            tri(verts,base if j==4 else point)
            verts=[(side*.24,.62,.04),(side*.48,.59,.015),(side*.46,tip-.12,-.04)]
            tri(verts,np.array([.47,.32,.30]) if j==4 else point*.72)
        elif seed%4==0 and j in [1,3,7]:
            tri([(side*.31,.53,0),(side*.65,.40,0),(side*.56,1.00,-.05)],base*.77)
        else:
            tri([(side*.29,.62,-.06),(side*.77,.36,-.02),(side*.67,-.12,.16)],base*.62)
            tri([(side*.32,.62,-.02),(side*.70,.40,.10),(side*.54,.30,.23)],base*.90)
    # Skull and fur.
    hr=np.array([.55,.56,.43])
    if j==4: hr=np.array([.62,.57,.44])
    if j==6: hr=np.array([.45,.55,.40])
    if not cat: hr=np.array([.61 if j!=3 else .55,.55,.45])
    hc=(0,.26,0.)
    sphere(hc,hr,part="head",texture=.08 if longfur else .025)
    fur(hc,hr,"head",16000 if longfur else 5000)
    # Bridge and muzzle volumes.
    if cat:
        if j==6:
            sphere((0,.19,.30),(.17,.30,.21),part="head",texture=.025)
        mc=base if j in [4,5] else point*1.17
        for side in [-1,1]:
            sphere((side*.085,-.005,.385),(.16,.12,.16),color=mc,texture=.05 if longfur else .025)
        nose_z=.50 if j!=4 else .46
        sphere((0,.065,nose_z),(.065,.042,.052),color=[.16,.10,.08] if j in [2,6] else [.43,.25,.23],texture=.01,gloss=.12)
        sphere((0,-.045,.49),(.009,.055,.008),color=[.09,.07,.06])
        for side in [-1,1]:
            sphere((side*.052,-.075,.473),(.061,.010,.014),color=mc*.55)
    else:
        mc=point if j==3 else (white*.92 if j==0 or seed%3!=1 else base*.74)
        sphere((0,-.055,.41),(.35 if j!=1 else .30,.245,.33),color=mc,texture=.025)
        for side in [-1,1]:
            sphere((side*.16,-.12,.56),(.20,.16,.22),color=mc*.93,texture=.025)
        sphere((0,-.245,.51),(.26,.030,.12),color=[.105,.075,.065])
        if seed%6==0:
            sphere((.02,-.38,.53),(.105,.20,.055),color=[.62,.31,.32],texture=.015)
        sphere((0,.025,.70),(.15,.095,.10),color=[.075,.065,.06],texture=.018,gloss=.15)
        for side in [-1,1]:
            sphere((side*.068,.01,.788),(.037,.025,.012),color=[.012,.01,.01])
    # Eyes with layered orbital, iris and pupil geometry.
    eye_x=.225 if cat else .26
    eye_y=.37
    if j==4: eye_x=.24; eye_y=.34
    for side in [-1,1]:
        cx=side*eye_x
        ez=.345 if cat else .35
        ew=.125 if cat else .10
        eh=.092 if cat else .072
        if j==4:ew=.145;eh=.12
        sphere((cx,eye_y,ez), (ew*1.15,eh*1.22,.105),color=point*.55)
        iris=np.array([.26,.52,.68]) if cat and j!=4 else (np.array([.65,.44,.12]) if cat else np.array([.27,.18,.09]))
        if j==4 and seed%3==2:iris=np.array([.45,.54,.29])
        sphere((cx,eye_y,ez+.035),(ew,eh,.09),color=iris,texture=.01,gloss=.14)
        sphere((cx,eye_y,ez+.112),(ew*(.25 if cat and seed%3 else .48),eh*.84,.016),color=[.012,.014,.013],gloss=.10)
        sphere((cx-.025,eye_y+.025,ez+.128),(.015,.013,.009),color=[.95,.97,.95])
        if not cat:
            sphere((cx,eye_y+.095,ez-.005),(.16,.055,.095),part="head",texture=.02)
    # Small-scale optical variation, fixed by seed rather than outputs.
    im=np.clip(im*(.90+.20*rng.random()),0,1)
    im=gaussian_filter(im,(.35,.35,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.005,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render3.py").write_text(code)
ns={};exec(code,ns)
images=np.stack([ns["render3"](j,seed) for seed in range(32) for j in range(8)])
for b in range(16):
    np.save(f"/work/threeD_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
print("Created 256 independent 3-D-style probes, range",images.min(),images.max())
