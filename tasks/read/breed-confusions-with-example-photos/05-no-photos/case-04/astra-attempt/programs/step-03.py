# WHY: Generate a fixed, procedural image set from breed appearance knowledge.
# This renderer contains no network evaluation and will not be tuned using outputs.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

N=144
yy,xx=np.mgrid[:N,:N]
sx=(xx+.5)/N*2-1
sy=1-(yy+.5)/N*2
BREEDS=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]

def rot(yaw,roll,pitch):
    cy,sy=np.cos(yaw),np.sin(yaw)
    cr,sr=np.cos(roll),np.sin(roll)
    cp,sp=np.cos(pitch),np.sin(pitch)
    return np.array([[cr,-sr,0],[sr,cr,0],[0,0,1.]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])

def render(j,n):
    # Seeds and all distributions are fixed independently of network behavior.
    rng=np.random.default_rng(170013+n*97)
    rg=np.random.default_rng(210011+n*101+j*10007)
    group=n//16
    yaw=rng.uniform(-.22,.22) if group==0 else rng.uniform(-.55,.55)
    roll=rng.uniform(-.12,.12) if group<3 else rng.uniform(-.24,.24)
    pitch=rng.uniform(-.10,.10)
    R=rot(yaw,roll,pitch)
    scale=[1.26,1.02,.78,1.40,1.04][group]*rng.uniform(.90,1.08)
    shift=np.array([rng.uniform(-.13,.13),[-.22,-.02,.16,-.33,-.02][group]+rng.uniform(-.08,.08),0])
    X=(sx-shift[0])/scale
    Y=(sy-shift[1])/scale
    bgtype=n%4
    coarse=gaussian_filter(rng.normal(size=(N,N,3)),(12,12,0))
    coarse/=max(coarse.std(),.0001)
    fine=gaussian_filter(rng.normal(size=(N,N,3)),(1.5,1.5,0))
    fine/=max(fine.std(),.0001)
    if bgtype==0:
        base=np.array([.32,.41,.22])
        im=base+.065*coarse+.025*fine
        ground=np.clip((-sy+.22)*1.2,0,1)[...,None]
        im=im*(1-.45*ground)+ground*.45*np.array([.40,.32,.23])
    elif bgtype==1:
        base=np.array([.62,.53,.43])
        im=base+.055*coarse+.016*fine
        planks=.035*np.sin(sx*26+sy*9)[...,None]*(sy<-.25)[...,None]
        im+=planks
    elif bgtype==2:
        base=rng.uniform(.20,.70,3)
        base=.65*base+.35*base.mean()
        im=base+.06*coarse+.025*fine
    else:
        base=np.array([.69,.70,.67])
        im=base+.04*coarse+.018*fine
    # Out-of-focus background objects, fixed independently of the animal.
    for k in range(5):
        cx,cy=rng.uniform(-1.4,1.4,2)
        rx,ry=rng.uniform(.15,.65,2)
        m=np.exp(-((sx-cx)/rx)**4-((sy-cy)/ry)**4)*rng.uniform(.06,.20)
        col=rng.uniform(.15,.85,3)
        im=im*(1-m[...,None])+col*m[...,None]
    shadow=np.exp(-((X/.75)**2+((Y+1.03)/.17)**2))*0.22
    im*=1-shadow[...,None]
    depth=np.full((N,N),-100.)
    noise=rg.normal(size=(N,N))
    texfine=gaussian_filter(noise,.5); texfine/=texfine.std()
    texmid=gaussian_filter(rg.normal(size=(N,N)),1.7);texmid/=texmid.std()
    polar=gaussian_filter(rg.normal(size=(400,300)),(.55,5),mode="wrap")
    polar/=polar.std()
    light=np.array([-.45,.65,.62]);light/=np.linalg.norm(light)
    point=np.array([.18,.12,.10]) if n%5 else np.array([.34,.33,.34])
    cream=np.array([.79,.72,.59])
    if n%7==0: cream=np.array([.86,.83,.77])
    white=np.array([.88,.87,.82])
    black=np.array([.055,.05,.045])
    tan=np.array([.62,.38,.15])
    coat=cream.copy()
    fur=[.075,.016,.060,.100,.100,.080,.010,.075][j]
    if j==3:
        palettes=np.array([[.86,.85,.80],[.54,.54,.53],[.71,.46,.23],[.29,.28,.27],
                           [.78,.70,.53],[.83,.82,.78],[.66,.63,.58],[.42,.38,.33]])
        coat=palettes[n%8]
    if j==1:
        palettes=np.array([[.70,.47,.25],[.73,.54,.34],[.82,.77,.65],[.12,.10,.09],
                           [.53,.31,.15],[.77,.56,.31],[.84,.81,.73],[.43,.26,.15]])
        coat=palettes[n%8]
        if n%9==0: fur=.045
    if j==4:
        palettes=np.array([[.72,.40,.13],[.72,.47,.22],[.78,.55,.29],[.84,.77,.62],
                           [.57,.32,.13],[.80,.50,.21],[.14,.12,.10],[.84,.83,.76]])
        coat=palettes[n%8]
    if j==2:
        point=np.array([.055,.05,.05]) if n%8 else np.array([.43,.21,.10])
    if j==7:
        coat=np.array([.61,.39,.19])
    # Slight individual color differences, independent of rendered shadows.
    coat*=rg.uniform(.92,1.06)
    cream*=rg.uniform(.96,1.04)

    def material(P,part):
        px,py,pz=P
        col=np.broadcast_to(coat,(N,N,3)).copy()
        if j in (0,5,6):
            col[:]=cream
            if part in ("head","muzzle","cheek"):
                width=.34 if j!=6 else .30
                mask=np.exp(-((px/width)**4+((py-.27)/.32)**4))
                mask=np.clip(mask*1.45,0,1)
                col=col*(1-mask[...,None])+point*mask[...,None]
                if j==5 and n%5!=4:
                    # Typical bicolor or mitted Ragdoll white inverted-V.
                    edge=.035+.52*np.maximum(.48-py,0)
                    m=np.clip((edge-np.abs(px))/.025+.5,0,1)*np.clip((.55-py)/.06,0,1)
                    if n%5==3: m*=.5
                    col=col*(1-m[...,None])+white*m[...,None]
            if part=="ear": col[:]=point
            if part=="body":
                blend=np.clip((-py-.15)*.22,0,.2)
                col=col*(1-blend[...,None])+point*blend[...,None]
                if j in (0,5): col=np.minimum(col+np.array([.04,.05,.07]),.94)
            if part=="paw":
                col[:]=white if j in (0,5) else point
            if part=="leg" and j==6:
                m=np.clip((-py-.50)*1.1,0,.9)
                col=col*(1-m[...,None])+point*m[...,None]
        elif j==3:
            if n%8 in (1,5,6,7):
                # Silver/tipped or tabby fur.
                wave=np.cos(23*px+3*np.sin(18*py))**8
                m=wave*np.clip((py-.20)*2+.2,0,.7)*.22
                col*=1-m[...,None]
            if part=="muzzle": col=np.minimum(col*1.08+.025,.94)
        elif j==1:
            if n%8==3:
                m=np.exp(-((px/.25)**2+((py-.08)/.17)**2))
                if part in ("muzzle","leg"): m=np.ones((N,N))
                col=col*(1-m[...,None])+np.array([.59,.36,.17])*m[...,None]
            elif part in ("muzzle","body","paw"):
                m=.35 if part!="body" else .5*np.exp(-(px/.24)**2)
                m=np.broadcast_to(m,(N,N))
                col=col*(1-m[...,None])+np.array([.85,.78,.64])*m[...,None]
            if part=="ear": col*=.85
        elif j==2:
            col[:]=white
            if part in ("head","cheek"):
                edge=.055+.18*np.maximum(.40-py,0)
                m=np.clip((np.abs(px)-edge)/.035,0,1)
                col=col*(1-m[...,None])+point*m[...,None]
            if part=="ear": col[:]=point
            if part=="body":
                m=(np.sin(px*8+py*5+n)*np.cos(py*5-px*4)>.32).astype(float)
                m=gaussian_filter(m,1)
                col=col*(1-m[...,None])+point*m[...,None]
        elif j==4:
            if part in ("muzzle","body","cheek"):
                m=np.exp(-((px/.35)**2+((py-.02)/.45)**2))*.35
                if part=="body": m=np.full((N,N),.35)
                col=col*(1-m[...,None])+np.minimum(coat*1.15+.07,.92)*m[...,None]
            if part=="ear": col*=.8
            if part=="head":
                m=np.clip((py-.36)*1.1,0,.25)
                col*=1-m[...,None]
        elif j==7:
            if part in ("body","tail"):
                col[:]=np.array([.30,.32,.33]) if n%3 else np.array([.18,.19,.20])
            else:
                col[:]=coat
                if part in ("head","cheek"):
                    m=np.clip((np.abs(px)-.20)*1.8,0,.6)*np.clip((py+.12),0,1)
                    col=col*(1-m[...,None])+np.array([.39,.36,.30])*m[...,None]
                if part=="muzzle": col=np.minimum(col*1.15+.025,.9)
                if part=="ear": col*=.7
        return col

    def draw_ell(c,r,part,angle=0,color=None,amount=1):
        nonlocal im,depth
        c=np.array(c,float);r=np.array(r,float)
        # Object orientation in animal coordinates.
        ca,sa=np.cos(angle),np.sin(angle)
        Q=np.array([[ca,-sa,0],[sa,ca,0],[0,0,1.]])
        T=R@Q
        A=T@np.diag(1/r**2)@T.T
        C=R@c
        dx=X-C[0];dy=Y-C[1]
        aa=A[2,2]
        bb=2*(A[0,2]*dx+A[1,2]*dy)
        cc=A[0,0]*dx**2+2*A[0,1]*dx*dy+A[1,1]*dy**2-1
        fuzz=fur*amount
        if fuzz:
            theta=np.arctan2(dy,dx)
            rim=map_coordinates(polar,[(theta+np.pi)/(2*np.pi)*399,np.full_like(theta,83)],order=1,mode="wrap")
            cc-=fuzz*(.5*rim+.20*texfine)
        disc=bb**2-4*aa*cc
        ok=disc>=0
        z=C[2]+(-bb+np.sqrt(np.maximum(disc,0)))/(2*aa)
        ok&=z>depth
        if not ok.any(): return
        pp=np.stack([X,Y,z])
        P=np.einsum("ij,jhw->ihw",R.T,pp)
        d=pp-C[:,None,None]
        normal=np.einsum("ij,jhw->ihw",A,d)
        normal/=np.maximum(np.linalg.norm(normal,axis=0,keepdims=True),1e-6)
        sh=.64+.36*np.maximum(np.einsum("i,ihw->hw",light,normal),0)
        sh*=.94+.06*np.maximum(normal[2],0)
        col=material(P,part) if color is None else np.broadcast_to(color,(N,N,3)).copy()
        if fuzz:
            # Radial fur on the face, predominantly downward fur on the body.
            px,py=P[0]-c[0],P[1]-c[1]
            theta=np.arctan2(py,px)
            rho=np.sqrt((px/r[0])**2+(py/r[1])**2)
            strands=map_coordinates(polar,[(theta+np.pi)/(2*np.pi)*399,rho*80+15],order=1,mode="wrap")
            if part in ("body","leg","cheek") and j in (7,2,5,3):
                vertical=map_coordinates(polar,[(P[0]*130+200)%399,(P[1]*60+110)%299],order=1,mode="wrap")
                strands=.4*strands+.6*vertical
            texture=.042*texfine+.045*texmid+min(fuzz*1.4,.13)*strands
            col*=np.clip(1+texture[...,None],.55,1.45)
        col*=sh[...,None]
        im[ok]=col[ok];depth[ok]=z[ok]

    def draw_triangle(vertices,part,inner=False):
        nonlocal im,depth
        V=np.array(vertices,float)
        VS=V@R.T
        x0,y0,z0=VS[0];x1,y1,z1=VS[1];x2,y2,z2=VS[2]
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den)<1e-7: return
        a=((y1-y2)*(X-x2)+(x2-x1)*(Y-y2))/den
        b=((y2-y0)*(X-x2)+(x0-x2)*(Y-y2))/den
        c=1-a-b
        edge=np.minimum(np.minimum(a,b),c)
        ok=edge>(-.02*texfine if not inner else 0)
        z=a*z0+b*z1+c*z2
        ok&=z>depth
        P=V[0,:,None,None]*a+V[1,:,None,None]*b+V[2,:,None,None]*c
        col=material(P,part)
        if inner:
            col=col*.45+np.array([.42,.25,.23])*.55
        col*=np.clip(.72+.24*np.maximum(edge,0)*3+.05*texfine,.55,1)[...,None]
        im[ok]=col[ok];depth[ok]=z[ok]

    # Body geometry: seated animal with visible chest, forelegs and paws.
    bw=[.44,.32,.37,.47,.46,.46,.32,.32][j]
    draw_ell((.30,-.65,-.16),(.30,.44,.25),"body",-.22)
    if j in (4,5,3):
        draw_ell((.48,-.49,-.15),(.14,.43,.15),"tail",-.7)
    draw_ell((0,-.43,-.05),(bw,.62,.31),"body",amount=1.5)
    for side in (-1,1):
        draw_ell((side*bw*.57,-.72,.20),(.11 if j not in (3,4,5) else .15,.37,.13),"leg",side*.05)
        draw_ell((side*bw*.57,-1.01,.25),(.14,.10,.17),"paw")
    hy=.31
    hrx=[.40,.33,.38,.44,.40,.42,.34,.34][j]
    hry=[.38,.33,.32,.39,.36,.38,.36,.34][j]
    if j in (2,7):
        for s in (-1,1):
            draw_ell((s*(hrx+.015),.20,.13),(.14,.35,.12),"ear",s*.13,amount=1.7)
    if j!=2:
        for s in (-1,1):
            h=[.38,.51,.0,.27,.29,.38,.44,.35][j]
            basey=hy+hry*.55
            xmid=hrx*.74
            v=np.array([[s*(xmid-.13),basey,.15],
                        [s*(xmid+.15),basey-.01,.10],
                        [s*(xmid+.055),basey+h,.08]])
            draw_triangle(v,"ear")
            vi=v*.65+v.mean(0)*.35
            vi[:,2]+=.015
            draw_triangle(vi,"ear",True)
    draw_ell((0,hy,.16),(hrx,hry,.30),"head",amount=1.2)
    if j in (0,2,3,4,5,7):
        for s in (-1,1):
            draw_ell((s*hrx*.65,hy-.15,.24),(hrx*.44,hry*.59,.21),"cheek",s*-.1,amount=1.5)
    # Brow and eye geometry.
    ex=hrx*.48
    ey=hy+.015 if j!=3 else hy-.01
    ez=.16+.30*np.sqrt(max(0,1-(ex/hrx)**2-((ey-hy)/hry)**2))
    er=[.075,.090,.092,.086,.063,.077,.070,.061][j]
    for s in (-1,1):
        # Surrounding fur lids; a glossy eye set into the face.
        draw_ell((s*ex,ey,ez-.004),(er*1.30,er*.91,.035),"head",s*.06,amount=.25)
        draw_ell((s*ex,ey,ez+.017),(er,er*.76,.032),"eye",color=np.array([.035,.027,.021]),amount=0)
        iris=np.array([.25,.49,.64]) if j in (0,5,6) else (np.array([.63,.37,.12]) if j==3 else np.array([.25,.15,.065]))
        draw_ell((s*ex,ey,ez+.040),(er*.63,er*.68,.016),"eye",color=iris,amount=0)
        pupil=.24 if j in (0,5,6) else .43
        draw_ell((s*ex,ey,ez+.055),(er*pupil,er*.56,.010),"eye",color=np.array([.013,.015,.017]),amount=0)
        draw_ell((s*ex-er*.20,ey+er*.24,ez+.064),(er*.16,er*.14,.008),"eye",color=np.array([.88,.91,.93]),amount=0)
    # Muzzle, nostrils, and chin.
    my=hy-.19 if j not in (2,3) else hy-.14
    mz=.43 if j not in (2,3) else .405
    mw=[.15,.16,.16,.17,.16,.16,.13,.14][j]
    for s in (-1,1):
        draw_ell((s*mw*.40,my-.018,mz),(mw*.68,.095,.095),"muzzle",amount=.3)
    draw_ell((0,my-.095,mz-.012),(mw*.70,.065,.055),"muzzle",amount=.4)
    nosecol=np.array([.11,.065,.055]) if j in (0,5,6) else np.array([.035,.029,.027])
    if j==3: nosecol=np.array([.42,.23,.22]) if n%8 in (0,2,4,5) else np.array([.18,.12,.12])
    nr=.047 if j in (0,3,5,6) else .062
    draw_ell((0,my+.027,mz+.093),(nr,nr*.64,.033),"nose",color=nosecol,amount=0)
    draw_ell((-.012,my+.039,mz+.120),(nr*.33,nr*.12,.004),"nose",color=np.minimum(nosecol+.10,1),amount=0)
    # Small mouth seam.
    draw_ell((0,my-.062,mz+.071),(.012,.032,.008),"nose",color=nosecol*.65,amount=0)
    # Fine whiskers (analytic line segments, not learned features).
    if j in (0,3,5,6) and n%3!=0:
        for s in (-1,1):
            for k in range(3):
                start=np.array([s*.08,my-.025+k*.018,mz+.09])
                end=np.array([s*(.36+.04*k),my-.02+(k-1)*.07,mz+.04])
                a=R@start;b=R@end
                dx=b[0]-a[0];dy=b[1]-a[1]
                t=np.clip(((X-a[0])*dx+(Y-a[1])*dy)/(dx*dx+dy*dy),0,1)
                dist=np.sqrt((X-a[0]-t*dx)**2+(Y-a[1]-t*dy)**2)
                alpha=np.clip(1-dist/.0035,0,.5)*(1-t*.6)
                z=a[2]+t*(b[2]-a[2])
                alpha*=z>depth
                im=im*(1-alpha[...,None])+np.array([.78,.76,.71])*alpha[...,None]
    # Camera-like exposure, mild blur, color balance and sensor noise.
    im=np.clip(im,0,1)
    im=im**rng.uniform(.90,1.12)
    im*=rng.uniform(.88,1.13)
    im*=np.array([rng.uniform(.97,1.04),rng.uniform(.98,1.02),rng.uniform(.95,1.05)])
    im=gaussian_filter(im,(rng.uniform(.35,.9),rng.uniform(.35,.9),0))
    # Area-like resampling to 64x64.
    gy,gx=np.mgrid[:64,:64]
    out=np.stack([map_coordinates(im[:,:,k],[(gy+.5)*N/64-.5,(gx+.5)*N/64-.5],order=1) for k in range(3)])
    out+=rng.normal(0,.006,out.shape)
    return (np.clip(out,0,1)-.5)*4
'''
Path("/work/render.py").write_text(code)
exec(compile(code,"/work/render.py","exec"))
imgs=np.stack([render(j,n).astype(np.float32) for n in range(80) for j in range(8)])
np.save("/work/probes_all.npy",imgs)
for b in range(40):
    np.save(f"/work/probes_{b:02d}.npy",imgs[b*16:(b+1)*16])
np.save("/work/probe_labels.npy",np.tile(np.arange(8),80))
print("Fixed probe set:",imgs.shape, "range:",float(imgs.min()),float(imgs.max()))
# A luminance thumbnail checks geometric placement, without evaluating the network.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    a=(imgs[j]/4+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print(BREEDS[j])
    print("\n".join("".join(row) for row in chars[np.clip((a*9).astype(int),0,9)]))
'''
'''
