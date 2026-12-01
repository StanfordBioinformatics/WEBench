# WHY: Build an independent fixed anatomical probe bank using analytic ellipsoid rendering only.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N; yy=(yy+.5)/N
out=Path("/work/profiles"); out.mkdir(exist_ok=True)
cats={2,5,6,7}
def rndfield(rng,size):
    a=zoom(rng.normal(size=(size,size)),N/size,order=1)[:N,:N]
    return a/(a.std()+1e-8)
def render(j,k):
    rng=np.random.default_rng(982311+7919*k)
    outdoor=bool(k%2)
    n=rndfield(rng,9); fine=rndfield(rng,64)
    if outdoor:
        bg=np.array([.34,.43,.24])+rng.normal(0,.035,3)
        im=np.broadcast_to(bg,(N,N,3)).copy()
        im+=n[:,:,None]*np.array([.065,.075,.04])+fine[:,:,None]*.018
    else:
        bg=np.array([.58,.54,.49])+rng.normal(0,.075,3)
        im=np.broadcast_to(bg,(N,N,3)).copy()
        im+=n[:,:,None]*.035+fine[:,:,None]*.012
        im-=np.clip((yy-.65)*.3,0,.10)[:,:,None]
    # Body height, length radius, torso radius, head height/size, ear length.
    specs={
        0:(.47,.83,.31, .99,.285,.335,.52),
        1:(.72,.64,.28,1.22,.240,.270,.28),
        2:(.64,.55,.29,1.10,.240,.235,.14),
        3:(.67,.64,.30,1.19,.255,.285,.43),
        4:(.91,.78,.31,1.52,.255,.295,.32),
        5:(.59,.57,.34,1.05,.280,.260,.12),
        6:(.71,.64,.33,1.22,.260,.255,.15),
        7:(.72,.55,.235,1.20,.205,.225,.19)}
    by,bl,bh,hy,hr,hh,ear=specs[j]
    hx=-bl*.90
    theta=rng.uniform(.10,1.02) # side to three-quarter view
    c,s=np.cos(theta),np.sin(theta)
    R=np.array([[c,0,-s],[0,1,0],[s,0,c]])
    if k<16:
        scale=.33*rng.uniform(.91,1.04)
        centerx=0.; bottom=.88
    else:
        scale=.69*rng.uniform(.90,1.08)
        centerx=c*hx-.06
        bottom=.47+hy*scale
    U=(xx-.5)/scale+centerx
    V=(bottom-yy)/scale
    depth=np.full((N,N),-1e20)
    cream=np.clip(np.array([.82,.78,.67])+rng.normal(0,.035,3),.05,.95)
    white=np.clip(np.array([.88,.86,.80])+rng.normal(0,.022,3),.05,.97)
    tan=np.clip(np.array([.54,.33,.15])+rng.normal(0,.045,3),.04,.9)
    dark=np.clip(np.array([.17,.12,.085])+rng.normal(0,.018,3),.025,.5)
    black=np.array([.045,.041,.036])+rng.uniform(0,.025)
    if j==3:
        base=[np.array([.64,.39,.16]),np.array([.24,.13,.075]),
              np.array([.075,.07,.065]),np.array([.71,.53,.30])][k%4]
    elif j==5:
        base=[np.array([.63,.64,.65]),white,np.array([.67,.46,.25]),
              np.array([.38,.37,.36])][k%4]
    else: base=cream if j in cats else white
    phases=rng.uniform(0,6.28,5)
    def color(part,X,Y,Z):
        C=np.broadcast_to(base,(N,N,3)).copy()
        rough=np.sin(23*X+phases[0])*np.sin(29*Y+phases[1])*np.sin(31*Z+phases[2])
        if j in [0,1]:
            C[:]=white
            if part in ["body","neck"]:
                saddle=1/(1+np.exp(np.clip(-35*(Y-by-.02+.025*rough),-50,50)))
                saddle*=1/(1+np.exp(np.clip(12*(np.abs(X)-bl*.77),-50,50)))
                C=C*(1-saddle[:,:,None])+black*saddle[:,:,None]
                end=np.clip((np.abs(X)-bl*.60)*5,0,.9)*(1-saddle)
                C=C*(1-end[:,:,None])+tan*end[:,:,None]
            elif part=="head":
                C[:]=tan
                # White blaze, cheeks and lower jowls.
                blaze=np.exp(-(Z/(.065 if j==1 else .085))**4)
                lower=np.clip((hy-Y-.04)*7,0,1)
                patch=np.maximum(blaze*.85,lower*.88)
                C=C*(1-patch[:,:,None])+white*patch[:,:,None]
            elif part=="ear":
                C[:]=tan*(.72 if j==0 else .95)
            elif part=="muzzle": C[:]=white
        elif j==4:
            C[:]=white
            speck=(np.sin(52*X+phases[0])*np.sin(57*Y+phases[1])*np.sin(63*Z+phases[2])>.42).astype(float)
            fleck=np.clip(speck*.82+.12*rough,0,.9)
            C=C*(1-fleck[:,:,None])+dark*fleck[:,:,None]
            if part=="ear": C[:]=dark
            if part=="head":
                patch=np.clip((np.abs(Z)-.12)*12,0,.9)
                C=C*(1-patch[:,:,None])+dark*patch[:,:,None]
        elif j in [2,6,7]:
            if part in ["ear","tail"]: C[:]=dark
            elif part=="head":
                m=np.clip((hx+.10-X)*5,0,1)
                C=C*(1-m[:,:,None])+dark*m[:,:,None]
                if j==6 and k%4!=0:
                    w=np.clip((hy+.13-Y)*.65,0,.25)
                    blaze=1/(1+np.exp(np.clip((np.abs(Z)-w)*65,-50,50)))
                    C=C*(1-blaze[:,:,None])+white*blaze[:,:,None]
            elif part=="muzzle":
                C[:]=white if j==6 and k%4!=0 else dark*1.28
            elif part=="leg":
                m=np.clip((.36-Y)*5,0,.95)
                C=C*(1-m[:,:,None])+dark*m[:,:,None]
                if j in [2,6]:
                    m=np.clip((.14-Y)*18,0,1)
                    C=C*(1-m[:,:,None])+white*m[:,:,None]
        tex=.028*fine+.025*rough+.02*np.sin(210*X+14*np.sin(15*Y)+phases[3])
        if j in [2,3,5,6]:
            tex+=.025*np.sin(90*Y+7*np.sin(55*X)+phases[4])
        return np.clip(C*(1+tex[:,:,None]),.01,1)
    light=np.array([-.4,.65,.64]); light/=np.linalg.norm(light)
    def ell(center,radii,part,constant=None):
        nonlocal im,depth
        center=np.array(center); radii=np.array(radii)
        cc=R@center
        Q=R@np.diag(1/radii**2)@R.T
        du=U-cc[0]; dv=V-cc[1]
        a=Q[2,2]
        b=Q[0,2]*du+Q[1,2]*dv
        q=Q[0,0]*du**2+2*Q[0,1]*du*dv+Q[1,1]*dv**2-1
        disc=b*b-a*q
        zlocal=(-b+np.sqrt(np.maximum(disc,0)))/a
        z=cc[2]+zlocal
        mask=(disc>=0)&(z>depth)
        if not mask.any(): return
        camera=np.stack([du,dv,zlocal],axis=-1)
        local=camera@R
        world=local+center
        normal=(local/radii**2)@R.T
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)+1e-10
        shade=.68+.32*np.maximum(normal@light,0)
        if constant is None:
            C=color(part,world[:,:,0],world[:,:,1],world[:,:,2])
        else: C=np.broadcast_to(np.asarray(constant),(N,N,3)).copy()
        C*=shade[:,:,None]
        im[mask]=C[mask]
        depth[mask]=z[mask]
    # Shadow and legs.
    shadow=np.exp(-((U/1.1)**2+((V-.055)/.09)**2))*0.23
    im*=1-shadow[:,:,None]
    zwidth=.22 if j not in [5,6] else .27
    for legx in [-bl*.62,bl*.66]:
        for legz in [-zwidth,zwidth]:
            legw=.11 if j in [0,3,5,6] else .075
            ell((legx,by*.48,legz),(legw,by*.55,legw),"leg")
            ell((legx-.045,.095,legz),(legw*1.45,.09,legw*1.15),"leg")
    ell((0,by,0),(bl,bh,zwidth*1.20),"body")
    ell((hx+.14,(by+hy)*.5,0),(.24,(hy-by)*.65+.11,.23),"neck")
    # Tail visible in profile.
    tailx=bl*.9
    for t in np.linspace(0,1,6):
        rad=(.045 if j not in [2,3,5,6] else .075)*(1-.4*t)
        ell((tailx+t*.38,by+.10+t*.35,0),(rad*1.8,rad*1.8,rad),"tail")
    ell((hx,hy,0),(hr,hh,hr*.92),"head")
    # Side ears; cat ears stand up, dog ears hang down.
    for side in [-1,1]:
        if j in cats:
            ell((hx+.035,hy+hh*.85,side*hr*.67),(.105,ear,.085),"ear")
        else:
            ell((hx+.075,hy-.21,side*hr*.89),(.15,ear,.085),"ear")
    if j in cats:
        for side in [-1,1]:
            ell((hx-hr*.80,hy-.065,side*.060),(.10,.075,.085),"muzzle")
        nx=hx-hr-0.005; ny=hy-.025
        ell((nx,ny,0),(.035,.032,.047),"nose",np.array([.25,.16,.15]))
    else:
        mlength=.23 if j in [0,4] else .18
        ell((hx-hr*.83,hy-.13,0),(mlength,.14,.18),"muzzle")
        nx=hx-hr*.83-mlength*.85; ny=hy-.08
        ell((nx,ny,0),(.075,.065,.105),"nose",black)
    # Eyes and reflected highlights on the front-side head surface.
    for side in [-1,1]:
        ex=hx-hr*.73; ey=hy+.055; ez=side*hr*.59
        ell((ex,ey,ez),(.055,.051,.055),"eye",black)
        iris=np.array([.24,.44,.60]) if j in [2,6,7] else np.array([.42,.30,.09]) if j==5 else np.array([.25,.14,.06])
        ell((ex-.018,ey,ez+side*.016),(.044,.039,.040),"eye",iris)
        ell((ex-.031,ey,ez+side*.025),(.028,.031,.025),"eye",black)
        ell((ex-.039,ey+.014,ez+side*.032),(.011,.011,.011),"eye",np.array([.85,.86,.84]))
    im*=rng.uniform(.87,1.10)
    im+=rng.normal(0,.004,im.shape)
    im=gaussian_filter(im,(.45,.45,0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    if k%3==0: im=im[:,::-1]
    return np.clip(im,0,1)
for b in range(16):
    inputs=[]
    for k in [2*b,2*b+1]:
        for j in range(8):
            im=render(j,k)
            inputs.append(((im.transpose(2,0,1)-.5)*4).astype(np.float32).reshape(-1))
    np.save(out/f"batch{b:02d}.npy",np.stack(inputs))
print("Saved 256 fixed geometric probes in 16 batches.")
print("Batches 00–07 full-body side/three-quarter; 08–15 closer head/shoulders.")
print("No network weights or outputs were accessed.")
