# WHY: Compose downstream spatial weight coefficients and measure their alignment with conv4; no image or hidden activation is evaluated.
import numpy as np
w=np.load("/work/weights.npz"); pa=np.load("/work/path_analysis.npz")
F2=pa["F2"]; F1=w["fc1_w"]; K4=pa["K4"]
def right_kernel(coeff,K):
    # Rows of a linear coefficient operator multiplied by a convolution matrix.
    n,co,h,ww=coeff.shape
    ci=K.shape[1]; kh,kw=K.shape[2:]; ph=kh//2; pw=kw//2
    out=np.zeros((n,ci,h,ww))
    for a in range(kh):
        dy=a-ph
        oy0=max(0,-dy); oy1=min(h,h-dy)
        for b in range(kw):
            dx=b-pw
            ox0=max(0,-dx); ox1=min(ww,ww-dx)
            z=np.einsum("nohw,oi->nihw",coeff[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
            out[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=z
    return out
np.savez("/work/spatial_kernel_constants.npz",K4=K4)
# Save the algebraic operator helper for repeatable weight analyses.
import inspect
src = '''import numpy as np
def right_kernel(coeff,K):
    n,co,h,ww=coeff.shape
    ci=K.shape[1]; kh,kw=K.shape[2:]; ph=kh//2; pw=kw//2
    out=np.zeros((n,ci,h,ww))
    for a in range(kh):
        dy=a-ph; oy0=max(0,-dy); oy1=min(h,h-dy)
        for b in range(kw):
            dx=b-pw; ox0=max(0,-dx); ox1=min(ww,ww-dx)
            out[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=np.einsum("nohw,oi->nihw",coeff[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
    return out
'''
open("/work/weight_operators.py","w").write(src)
yy,xx=np.mgrid[:8,:8]; rr=(yy-3.5)**2+(xx-3.5)**2
records={}
for mode in ["signed","headpos","guided","guided_signedhead"]:
    top=(np.maximum(F2,0) if mode in ["headpos","guided"] else F2)@F1
    if mode in ["guided","guided_signedhead"]: top=np.maximum(top,0)
    for width in [np.inf,4,2,1]:
        pool=np.ones((8,8)) if np.isinf(width) else np.exp(-rr/(2*width**2))
        pool/=np.linalg.norm(pool)
        P=right_kernel(top[:,:,None,None]*pool,w["conv6_w"])
        if mode in ["guided","guided_signedhead"]: P=np.maximum(P,0)
        P=right_kernel(P,w["conv5_w"])
        P-=P.mean(0)
        R=right_kernel(P,K4).reshape(16,-1); D=P.reshape(16,-1)
        G=D@D.T; B=R@D.T
        eig,V=np.linalg.eigh(G)
        H=(V*np.where(eig>1e-9,1/np.sqrt(np.maximum(eig,1e-9)),0))@V.T
        q=np.diag(H@B@H)
        raw=np.diag(B)/np.diag(G)
        ridge=np.diag(B@np.linalg.pinv(G+.1*np.trace(G)/15*np.eye(16)))
        records[f"{mode}_{width}"]=q
        print(mode,"width",width)
        print("white",np.round(q,3),"lowest",np.argsort(q)[:6])
        print("raw  ",np.round(raw,3),"lowest",np.argsort(raw)[:6])
        print("ridge",np.round(ridge,3),"lowest",np.argsort(ridge)[:6])
np.savez("/work/spatial_scores.npz",**records)
