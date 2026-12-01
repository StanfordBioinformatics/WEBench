# WHY: Prebuild fixed morphology diagnostics from stated anatomical traits.
# This code renders images only; it does not evaluate or optimize the network.
from pathlib import Path
import numpy as np
src=Path("/work/render_fixed.py").read_text()
src=src.replace(
    "rr=dx*dx+dy*dy\n        perturb=",
    """# A wedge-shaped Siamese skull, broader at the temples than the chin.
        main_head = (abs(ex-cx)<1e-12 and abs(ey-cy)<1e-12
                     and abs(rx-hw)<1e-12 and abs(ry-hh)<1e-12)
        if j==6 and main_head:
            dx=dx/np.clip(.91-.27*dy,.57,1.25)
        rr=dx*dx+dy*dy
        perturb=""")
src=src.replace(
    "mask=np.clip((1+perturb-rr)*N*min(rx,ry)*.55+.5,0,1)*alpha",
    """theta=np.arctan2(dy,dx)
        if rough>.005:
            perturb += rough/max(rx,ry)*(.55*np.sin(theta*43+2*n2)
                                         +.25*np.sin(theta*79+n1))
        mask=np.clip((1+perturb-rr)*N*min(rx,ry)*.55+.5,0,1)*alpha""")
src=src.replace(
    "if rough>.005: tex+=.019*n2",
    """if rough>.005:
                # Radial strands have a fixed amplitude, not a fitted one.
                tex += .022*n2 + .035*np.sin(theta*67-9*np.sqrt(rr)+1.4*n2)
                tex += .018*np.sin(theta*113-15*np.sqrt(rr)+n1)""")
src=src.replace(
    "    # Ears behind head.",
    """    # Long fur creates a ruff outside the skull.
    if j in (2,4,5):
        ell(cx,cy+hh*.18,hw*1.18,hh*1.17,coat,fur*1.2)

    # Ears behind head.""")
src=src.replace(
    "if j==6: mask=np.clip(mask*1.65,0,1)",
    "if j==6: mask=np.clip(mask*2.4,0,1)")
src=src.replace(
    "    coat=np.clip(coat, .04,.95)",
    """    if not cat:
        hw*=1.05
        hh*=1.03
        muz*=1.20
    coat=np.clip(coat, .04,.95)""")
src=src.replace(
    "        # Lower lip/jowl.",
    """        # Lower lip/jowl.""")
src=src.replace(
    "    # Short mouth line and subtle whisker lines (not a cartoon outline).",
    """    # A fixed open-mouth variant for dogs, with shaded lower jaw and tongue.
    if not cat and k%2==0:
        ell(cx,nose_y+hh*.36,muz*.68,hh*.18,np.array([.10,.075,.07]),0,True)
        ell(cx,nose_y+hh*.43,muz*.30,hh*.16,np.array([.61,.32,.34]),0,True)

    # Short mouth line and subtle whisker lines (not a cartoon outline).""")
Path("/work/morphology_fixed.py").write_text(src)
ns={}
exec(src,ns)
imgs=[]; meta=[]
for k in range(80,112):
    for j in [2,4,5,6]:
        imgs.append((ns["portrait"](j,k)-.5)/.25)
        meta.append((j,k))
for k in range(80,88):
    for j in [0,1,3,7]:
        imgs.append((ns["portrait"](j,k)-.5)/.25)
        meta.append((j,k))
imgs=np.stack(imgs)
np.save("/work/morphology_portraits.npy",imgs)
np.save("/work/morphology_meta.npy",np.array(meta))
for b in range(10):
    np.save(f"/work/morphology_batch_{b:02d}.npy",
            imgs[b*16:(b+1)*16].reshape(16,-1))
print("Fixed diagnostic set:",imgs.shape,"range",imgs.min(),imgs.max())
print("Images per breed:",np.bincount(np.array(meta)[:,0],minlength=8))
