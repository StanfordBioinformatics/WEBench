# WHY: Build an independent, fixed 3-D shaded diagnostic bank. This renderer uses geometry only and never evaluates the classifier.
from pathlib import Path
code=r'''
import numpy as np, json
from scipy.ndimage import gaussian_filter
N=128
yv,xv=np.mgrid[-1.25:1.25:complex(N),-1.25:1.25:complex(N)]
O=np.stack([xv,yv,np.full_like(xv,-4.)],axis=-1)
D=np.array([0.,0.,1.])
def rot_y(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rot_z(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def sig(x):return 1/(1+np.exp(np.clip(-x,-40,40)))
def render(style,coat,bg,yaw=0.,seed=73):
    rng=np.random.default_rng(seed)
    noise=rng.normal(size=(N,N))
    hi=gaussian_filter(noise,.65); hi/=hi.std()
    lo=gaussian_filter(noise,10); lo/=lo.std()
    md=gaussian_filter(noise,2);md/=md.std()
    if bg=="green": base=np.array([.32,.40,.22])
    else: base=np.array([.50,.46,.40])
    image=base+.045*lo[:,:,None]+.018*md[:,:,None]
    depth=np.full((N,N),np.inf)
    Rg=rot_y(yaw)
    light=np.array([-.42,-.65,-.75]); light/=np.linalg.norm(light)
    definitions={
     "fawn_black_blaze":([.67,.40,.19],"mask",.055,False),
     "fawn_black_noblaze":([.67,.40,.19],"mask",0,False),
     "brindle_black_blaze":([.53,.35,.22],"mask",.055,True),
     "black_whitebib":([.105,.10,.09],"plain",.035,False),
     "bluegray_whitebib":([.37,.39,.40],"plain",.035,False),
     "white_brownpatch":([.89,.87,.81],"brownpatch",0,False),
     "white_blackpatch":([.89,.87,.81],"blackpatch",0,False),
     "tan_whitebib":([.55,.37,.23],"plain",.045,False)
    }
    main,pat,blaze,brindle=definitions[coat];main=np.array(main)
    white=np.array([.90,.88,.83]);black=np.array([.07,.06,.05])
    def material(P,part):
        x,y,z=P[:,:,0],P[:,:,1],P[:,:,2]
        col=np.broadcast_to(main,P.shape).copy()
        if part=="head":
            if pat=="mask":
                m=sig(25*(.29-np.abs(x)))*sig(28*(y+.36))
                col=col*(1-m[:,:,None])+black*m[:,:,None]
            if pat.endswith("patch"):
                patch=sig(35*(1-((x+.28)/.31)**2-((y+.45)/.42)**2))
                sec=np.array([.32,.17,.08]) if pat=="brownpatch" else black
                col=col*(1-patch[:,:,None])+sec*patch[:,:,None]
            if blaze:
                m=sig(100*(blaze-np.abs(x)))*sig(35*(y+.56))
                col=col*(1-m[:,:,None])+white*m[:,:,None]
        if part=="muzzle":
            if pat=="mask": col[:]=black
            if pat.endswith("patch"):col[:]=white*.96
            # Slight pale chin and lateral jowls.
            m=sig(45*(y-.22))
            if pat=="mask":col=col*(1-m[:,:,None])+white*.8*m[:,:,None]
            if blaze:
                m=sig(65*(blaze*1.4-np.abs(x)))
                col=col*(1-m[:,:,None])+white*.92*m[:,:,None]
        if part=="body":
            m=sig(45*(.30-np.abs(x)))*sig(25*(y-.36))
            col=col*(1-m[:,:,None])+white*m[:,:,None]
        if part=="ear":
            col*=.72
            if pat=="mask":col*=.65
        if brindle and part in ["head","body","ear"]:
            stripe=sig(6*(np.sin(44*x+13*y+2.2*np.sin(11*y+4*x))-.05))
            col*=1-.55*stripe[:,:,None]
        # Small surface color variation, independent of the network.
        tex=.018*np.sin(78*x+24*y+8*z)+.012*np.sin(130*x-49*y+13*z)
        return np.clip(col+tex[:,:,None],0,1)
    def add(center,radii,part,color=None,R=None,spec=0.):
        nonlocal image,depth
        R=np.eye(3) if R is None else R
        R=Rg@R
        center=Rg@np.array(center)
        radii=np.array(radii)
        M=R@np.diag(1/radii**2)@R.T
        Q=O-center
        A=D@M@D
        B=2*np.einsum("...i,i->...",Q,M@D)
        C=np.einsum("...i,ij,...j->...",Q,M,Q)-1
        disc=B*B-4*A*C
        t=(-B-np.sqrt(np.maximum(disc,0)))/(2*A)
        mask=(disc>0)&(t>0)&(t<depth)
        if not np.any(mask):return
        P=O+t[:,:,None]*D
        normals=np.einsum("ij,...j->...i",M,P-center)
        normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-8)
        shade=.35+.65*np.maximum(0,normals@light)
        Pc=P@Rg
        albedo=material(Pc,part) if color is None else np.broadcast_to(np.array(color),P.shape)
        half=light+np.array([0,0,-1.]);half/=np.linalg.norm(half)
        gloss=spec*np.maximum(0,normals@half)**35
        rgb=albedo*shade[:,:,None]+gloss[:,:,None]+.007*hi[:,:,None]
        image[mask]=rgb[mask];depth[mask]=t[mask]
    # Common sitting torso and front legs.
    add([0,.94,.43],[.63,.98,.47],"body")
    for side in [-1,1]:
        add([side*.32,1.03,-.02],[.17,.75,.19],"body")
    styles={
     "tall_square":(.50,.65,.47,.31,.28,.35,.22,.095),
     "broad_short":(.64,.55,.47,.37,.24,.27,.27,.11),
     "round_compact":(.57,.54,.47,.30,.23,.27,.255,.09),
     "wedge_medium":(.53,.59,.45,.29,.24,.32,.23,.09)
    }
    hw,hh,hz,mw,mh,mz,ex,nr=styles[style]
    # Pendulous/rose ears, a skull and cheeks.
    for side in [-1,1]:
        if style=="tall_square":
            add([side*.49,-.63,.025],[.18,.39,.13],"ear",R=rot_z(side*.35))
        elif style=="wedge_medium":
            add([side*.40,-.82,.04],[.16,.29,.13],"ear",R=rot_z(side*.37))
        else:
            add([side*.49,-.72,.04],[.19,.23,.13],"ear",R=rot_z(side*.65))
    add([0,-.32,0],[hw,hh,hz],"head")
    for side in [-1,1]:
        add([side*hw*.61,-.05,-.15],[hw*.43,.28,.30],"head")
    # Eye sockets, eye globes, iris discs, pupils and catchlights.
    ey=-.41
    for side in [-1,1]:
        add([side*ex,ey,-.405],[.135,.105,.10],"fixed",color=[.08,.065,.05])
        add([side*ex,ey,-.453],[.084,.074,.065],"fixed",color=[.20,.13,.075],spec=.11)
        add([side*ex,ey,-.513],[.052,.055,.012],"fixed",color=[.48,.31,.13],spec=.08)
        add([side*ex,ey,-.526],[.026,.037,.007],"fixed",color=[.015,.014,.012],spec=.11)
        add([side*ex-.018,ey-.018,-.535],[.012,.012,.006],"fixed",color=[.94,.95,.94])
    # Lower jaw, paired upper jowls, nose, and nostrils.
    add([0,.24,-.31],[mw*.94,.16,mz*.91],"muzzle")
    for side in [-1,1]:
        add([side*mw*.40,.075,-.41],[mw*.66,mh,mz],"muzzle")
    nosez=-.41-mz-.018
    add([0,-.015,nosez],[nr*1.65,.088,.075],"fixed",color=[.045,.038,.033],spec=.12)
    for side in [-1,1]:
        add([side*nr*.84,-.003,nosez-.061],[nr*.36,.026,.023],"fixed",color=[.008,.007,.006])
    image=np.clip(image,0,1)
    image=gaussian_filter(image,(.35,.35,0))
    image=image.reshape(64,2,64,2,3).mean(axis=(1,3))
    return (image.transpose(2,0,1)-.5)*4
if __name__=="__main__":
    styles=["tall_square","broad_short","round_compact","wedge_medium"]
    coats=["fawn_black_blaze","fawn_black_noblaze","brindle_black_blaze","black_whitebib",
           "bluegray_whitebib","white_brownpatch","white_blackpatch","tan_whitebib"]
    meta=[]
    for bgi,bg in enumerate(["neutral","green"]):
        for si,style in enumerate(styles):
            imgs=[]
            for ci,coat in enumerate(coats):
                imgs.append(render(style,coat,bg,yaw=.14,seed=97+bgi))
                meta.append(dict(batch=bgi*2+si//2,within=(si%2)*8+ci,style=style,coat=coat,bg=bg))
            if si%2==0:first=imgs
            else:np.save(f"/work/solid_{bgi*2+si//2}.npy",np.array(first+imgs,dtype=np.float32).reshape(16,-1))
    json.dump(meta,open("/work/solid_meta.json","w"))
    print("Saved four 16-image batches: two geometry pairs, neutral then green.")
    print("Coats:",coats)
'''
Path("/work/render_solid.py").write_text(code)
exec(compile(code,"/work/render_solid.py","exec"))
