# WHY: Apply a predeclared full-body composition to existing diagnostic designs.
# Only image construction and resampling occur here; no network is evaluated.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
D=np.load("/work/portrait_design.npz")
old=D["images"].reshape(-1,3,64,64)*.25+.5
conditions=D["conditions"]
Y,X=np.mgrid[:64,:64].astype(float)
def ell(cx,cy,rx,ry,soft=1):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/soft+.5,0,1)
colors={
 "point":([.79,.73,.62],[.20,.15,.12]),
 "blaze":([.85,.83,.76],[.22,.19,.18]),
 "white":([.83,.81,.75],[.73,.70,.64]),
 "gray":([.49,.48,.46],[.39,.37,.35]),
 "tan":([.67,.48,.30],[.63,.43,.25]),
 "orange":([.74,.45,.20],[.65,.36,.15]),
 "blackwhite":([.84,.83,.78],[.10,.10,.10]),
 "graytan":([.61,.43,.24],[.28,.29,.32])}
sel=list(range(16))+list(range(24,32))
images=[]; metadata=[]
for idx in sel:
    kind,pat,fur=conditions[idx]; fur=int(fur)
    for rep in range(4):
        rng=np.random.default_rng(700+rep)
        bg=np.array([[.39,.43,.32],[.49,.42,.34],[.48,.49,.50],[.29,.35,.30]])[rep]
        im=bg[:,None,None]+gaussian_filter(rng.normal(size=(3,64,64)),(0,4,4))*.10
        base,dark=map(np.asarray,colors[pat])
        bc=dark if pat=="graytan" else base
        n=rng.normal(size=(64,64))
        t=gaussian_filter(n,(2,.5) if fur else (1,1))
        t=t/t.std()*(.045 if fur else .018)
        body=ell(32,43,20 if fur else 17,26,2 if fur else .9)
        shade=.77+.23*np.sqrt(np.maximum(0,1-((X-30)/23)**2-((Y-40)/32)**2))
        col=bc[:,None,None]*shade+t
        im=im*(1-body)+np.clip(col,0,1)*body
        for side in [-1,1]:
            paw=ell(32+side*9,57,6,9,1.2)
            pc=base
            if pat=="point":
                pc=np.array([.85,.82,.74]) if kind=="round" else dark
            if pat=="blaze": pc=np.array([.89,.87,.82])
            if pat=="graytan": pc=base
            im=im*(1-paw)+np.clip(pc[:,None,None]*.9+t,0,1)*paw
        if pat=="blackwhite":
            patch=ell(40,44,8,18,2)*body
            im=im*(1-patch)+np.clip(dark[:,None,None]+t,0,1)*patch
        # Two predetermined head scales, with matched inherited backgrounds.
        sz=32 if rep<2 else 38
        p=old[idx*4+rep]
        p=gaussian_filter(p,(0,.55,.55))
        small=zoom(p,(1,sz/64,sz/64),order=1)
        sy,sx=np.mgrid[:sz,:sz]
        yn=sy*64/sz; xn=sx*64/sz
        alpha=np.maximum(
            np.clip((1-np.sqrt(((xn-32)/23)**2+((yn-33)/24)**2))*10+.5,0,1),
            np.clip((1-np.sqrt(((xn-32)/27)**2+((yn-16)/14)**2))*8+.5,0,1))
        alpha*=np.clip((55-yn)/6,0,1)
        y0=2; x0=(64-sz)//2
        im[:,y0:y0+sz,x0:x0+sz]=im[:,y0:y0+sz,x0:x0+sz]*(1-alpha)+small*alpha
        im=np.clip(im,0,1)
        images.append(((im-.5)/.25).astype(np.float32).ravel())
        metadata.append((idx,kind,pat,fur,rep,sz))
images=np.asarray(images)
for b in range(6): np.save(f"/work/body_{b}.npy",images[b*16:(b+1)*16])
np.savez("/work/body_design.npz",images=images,condition_indices=np.asarray(sel))
open("/work/body_metadata.txt","w").write("\n".join(map(str,metadata)))
print("Created",len(images),"fixed framing diagnostics; conditions",sel)
