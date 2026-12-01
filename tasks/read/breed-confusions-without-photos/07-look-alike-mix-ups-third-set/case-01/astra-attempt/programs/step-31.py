# WHY: Build a predeclared, balanced probe audit from breed knowledge; no network evaluation or response-based optimization.
from pathlib import Path
import numpy as np
s=Path("/work/render_probes.py").read_text()
s=s.replace("from scipy.ndimage import gaussian_filter, zoom",
            "from scipy.ndimage import gaussian_filter, zoom, map_coordinates")
s=s.replace("def render(breed, sample):",
"""def render(breed, sample, bg_index, palette_index, camera_scale, texture_scale, pattern_index):
    pal=palette_index
    pat=pattern_index""")
s=s.replace("bgkind=sample%4","bgkind=bg_index")
s=s.replace("scale=rng.uniform(.91,1.09)*(1.10 if close else .91)",
            "scale=rng.uniform(.96,1.04)*camera_scale")
s=s.replace("fur = breed in [2,4,5]", """fur = breed in [2,4,5]
    polar=rng.normal(size=(300,512))
    polar=gaussian_filter(polar,(4.5 if fur else 1.2,.65),mode="wrap")
    radius=np.sqrt(U**2+(V+.02)**2)
    angle=(np.arctan2(V+.02,U)/(2*np.pi)+.5)*511
    strands=map_coordinates(polar,[radius*130,angle],order=1,mode="wrap")
    strands/=strands.std()+1e-9""")
# Separate coat and pattern variables from pose/lighting seed and background.
s=s.replace("[sample%5]","[pal%5]").replace("[sample%4]","[pal%4]").replace("[sample%6]","[pal%6]")
s=s.replace("sample%6 in [0,3]","pal%6 in [0,3]")
s=s.replace("sample%4!=0","pat%4!=0").replace("sample%4==0","pat%4==0")
s=s.replace("sample%4==1","pat%4==1")
s=s.replace("sample%3==0","pat%3==0").replace("sample%3!=1","pat%3!=1")
# Restore camera close flag to a seed-specific rather than breed-pattern-specific setting.
s=s.replace("close=pat%3==0","close=sample%3==0")
s=s.replace("sample%2 else","pat%2 else")
s=s.replace("(fine*2.0+mid*2.8)[...,None]*texture",
            "(fine*4.0+mid*6.0+strands*8.0)[...,None]*texture*texture_scale")
Path("/work/render_audit.py").write_text(s)
ns={}
exec(s,ns)
cats={2,4,5,6}
meta=[]
for j in range(8):
    arr=[]
    for tex in range(2 if j in cats else 1):
        for crop in range(2):
            for pal in range(4):
                for bg in range(4):
                    # Pattern is balanced over palette/background/crop, not selected by outputs.
                    pattern=(pal+bg+2*crop+tex)%4
                    sample=400+32*tex+16*crop+4*pal+bg
                    img=ns["render"](j,sample,bg,pal,[1.35,1.85][crop],
                                     [0.8,1.35][tex],pattern)
                    arr.append(img)
                    meta.append((j,len(arr)-1,bg,pal,crop,tex,pattern))
    a=np.stack(arr).astype(np.float32).reshape(len(arr),-1)
    for p in range(len(a)//16):
        np.save(f"/work/audit_b{j}_p{p}.npy",a[p*16:(p+1)*16])
    print("breed",j,"fixed audit inputs",len(a),"range",a.min(),a.max())
np.save("/work/audit_metadata.npy",np.array(meta))
print("Total audit inputs",len(meta),"in 24 batches.")
