# WHY: Build a fixed 3D-style appearance study from anatomy and coat priors, without network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
N=128
gy,gx=np.mgrid[0:N,0:N].astype(float)

def make(j,k):
    r=np.random.default_rng(60019+379*k)
    scale=25 if k<16 else 32
    X=(gx-63.5)/scale
    Y=(gy-61.5)/scale
    yaw=[-.42,-.16,.16,.42][(k//4)%4]
    R=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    bgidx=(k//2)%4
    bg=np.array([[.57,.63,.45],[.61,.55,.48],[.70,.71,.72],[.44,.48,.49]])[bgidx]
    bgnoise=gaussian_filter(r.normal(size=(N,N)),3.5)
    bgnoise/=bgnoise.std()
    im=np.broadcast_to(bg,(N,N,3)).copy()+(.045*bgnoise)[...,None]
    im+=((gy/N-.5)*.05)[...,None]
    depth=np.full((N,N),-100.)
    if j==1:
        coat=np.array([[.67,.47,.28],[.80,.67,.46],[.28,.25,.21],[.78,.75,.67]])[k%4]
        a,b,c=.75,.88,.68;fur=0;eyex=.32;eyey=-.13
        iris=np.array([.34,.23,.10]);my=.34;protrude=.30
    elif j==3:
        coat=np.array([[.86,.85,.81],[.72,.73,.73],[.47,.48,.50],[.77,.62,.44]])[k%4]
        a,b,c=1.02,.88,.72;fur=38;eyex=.40;eyey=-.10
        iris=np.array([.68,.44,.14]);my=.12;protrude=.13
    elif j==4:
        coat=np.array([[.77,.51,.24],[.86,.72,.46],[.67,.40,.19],[.86,.81,.71]])[k%4]
        a,b,c=.95,.98,.72;fur=42;eyex=.34;eyey=-.12
        iris=np.array([.32,.22,.10]);my=.34;protrude=.31
    else:
        coat=np.array([.86,.84,.80])
        a,b,c=.80,.98,.72;fur=22;eyex=.35;eyey=-.18
        iris=np.array([.32,.56,.73]);my=.34;protrude=.22
    dark=np.array([[.27,.22,.19],[.43,.42,.43],[.20,.16,.14],[.47,.42,.37]])[k%4]
    L=np.array([-.35,-.45,1.0]);L/=np.linalg.norm(L)
    fine=gaussian_filter(r.normal(size=(N,N)),(.8,.4));fine/=fine.std()
    coarse=gaussian_filter(r.normal(size=(N,N)),2.1);coarse/=coarse.std()
    texture=.017*fine+.019*coarse
    def ell(center,radii,color,kind="fur",special=False):
        nonlocal depth,im
        center=np.array(center,float);rr=np.array(radii,float)
        cen=R@center
        E=R@np.diag(1/rr**2)@R.T
        dx=X-cen[0];dy=Y-cen[1]
        AA=E[2,2];BB=2*(E[0,2]*dx+E[1,2]*dy)
        CC=E[0,0]*dx*dx+2*E[0,1]*dx*dy+E[1,1]*dy*dy-1
        disc=BB*BB-4*AA*CC
        z=(-BB+np.sqrt(np.maximum(disc,0)))/(2*AA)
        zglobal=z+cen[2]
        mask=(disc>=0)&(zglobal>depth)
        d=np.stack([dx,dy,z],axis=2)
        normal=np.einsum("ij,hwj->hwi",E,d)
        normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1e-8)
        shade=.55+.43*np.maximum(normal@L,0)
        local=np.einsum("ij,hwj->hwi",R.T,d)+center
        col=np.broadcast_to(np.asarray(color),(N,N,3)).copy()
        if special and j==5:
            u=local[:,:,0]/a;v=local[:,:,1]/b
            p=np.clip((np.abs(u)-(.10+.48*np.maximum(v+.23,0)))*7,0,1)
            col=col*(1-p[...,None])+dark*p[...,None]
        if special and j==4:
            v=local[:,:,1]/b
            p=np.clip((v-.02)*.3,0,.25)
            col=col*(1-p[...,None])+(np.minimum(coat+.16,.96))*p[...,None]
        if kind=="eye":
            q=np.einsum("ij,hwj->hwi",R.T,d)
            rad=(q[:,:,0]/rr[0])**2+(q[:,:,1]/rr[1])**2
            irispart=rad<.55
            col[irispart]=iris
            pupil=(np.abs(q[:,:,0])<rr[0]*(.20 if j in [3,5] else .32))&(np.abs(q[:,:,1])<rr[1]*.65)
            col[pupil]=[.015,.018,.017]
            glint=np.maximum(normal@L,0)**55
            col=col*(.65+.35*shade[...,None])+glint[...,None]*.65
        elif kind=="nose":
            col=col*shade[...,None]+(np.maximum(normal@L,0)**24)[...,None]*.17
        else:
            col=(col+texture[...,None]*(.5 if j==1 else 1))*shade[...,None]
        depth[mask]=zglobal[mask];im[mask]=np.clip(col[mask],0,1)
    def triangle(verts,color):
        nonlocal depth,im
        p=np.array(verts)@R.T
        x0,y0=p[0,:2];x1,y1=p[1,:2];x2,y2=p[2,:2]
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        u=((y1-y2)*(X-x2)+(x2-x1)*(Y-y2))/den
        v=((y2-y0)*(X-x2)+(x0-x2)*(Y-y2))/den
        t=1-u-v
        z=u*p[0,2]+v*p[1,2]+t*p[2,2]
        m=(u>=0)&(v>=0)&(t>=0)&(z>depth)
        col=np.asarray(color)*(.82+.12*u[...,None])+texture[...,None]*.3
        im[m]=np.clip(col[m],0,1);depth[m]=z[m]
    ell([0,1.65,-.35],[1.2,1.75,.65],coat)
    ell([0,.95,-.12],[1.05,1.12,.72],coat)
    for s in [-1,1]:
        h={1:1.00,3:.28,4:.46,5:.64}[j]
        ec=dark if j==5 else coat*.84
        triangle([[s*.35,-.47,.05],[s*.94,-.43,.01],[s*.85,-.65-h,.08]],ec)
        triangle([[s*.52,-.60,.09],[s*.82,-.58,.09],[s*.82,-.65-h*.76,.12]],
                 np.array([.50,.34,.30]) if j in [1,3] else ec*.70)
    # Small overlapping fur clumps provide a breed-dependent soft outline.
    for q in range(fur):
        theta=r.uniform(0,2*np.pi)
        if np.sin(theta)<-.65: continue
        rr=r.uniform(.075,.14)
        center=[a*np.cos(theta)*1.0,b*np.sin(theta)*1.0,-.10+r.uniform(-.08,.08)]
        ell(center,[rr*1.1,rr*1.35,rr],coat*(.94+r.uniform(0,.10)))
    ell([0,0,0],[a,b,c],coat,special=True)
    # Forehead and two eye spheres.
    for s in [-1,1]:
        eyez=c*np.sqrt(max(.05,1-(eyex/a)**2-(eyey/b)**2))
        ew={1:.16,3:.17,4:.115,5:.135}[j]
        eh={1:.135,3:.15,4:.095,5:.108}[j]
        ell([s*eyex,eyey,eyez+.015],[ew,eh,.10],[.035,.03,.025],kind="eye")
    # Muzzle mounds, then nose.
    mz=c*np.sqrt(max(.05,1-(my/b)**2))
    muzzle=coat if j!=5 else np.array([.90,.88,.84])
    if j in [1,4]:muzzle=np.minimum(coat+.10,.95)
    for s in [-1,1]:
        ell([s*.13,my,mz-.01],[.24,.19,protrude],muzzle)
    nosecolor=[.25,.13,.13] if j==3 else [.035,.03,.026]
    ell([0,my-.07,mz+protrude-.035],[.115 if j in [3,5] else .145,.067,.09],nosecolor,kind="nose")
    # Chin below the muzzle, slightly darkened.
    ell([0,my+.23,mz-.08],[.22,.10,.12],muzzle*.89)
    im=gaussian_filter(np.clip(im,0,1),(.55,.55,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

meta=[]
for batch in range(8):
    ims=[]
    for k in range(4*batch,4*batch+4):
        for j in [1,3,4,5]:
            ims.append(make(j,k));meta.append((batch,k,j))
    np.save(f"/work/solid_{batch:02d}.npy",np.stack(ims))
np.save("/work/solid_meta.npy",np.array(meta))
print("Prepared 8 fixed batches: 32 shaded-view probes per unresolved breed.")
