# WHY: Build fixed, matched procedural comparisons from breed morphology, without any output-based parameter selection or optimization.
from pathlib import Path
import numpy as np
src=Path("/work/second_renderer.py").read_text()
src=src.replace("931027+10000*j+100*kind+rep","120031+100*kind+rep")
src=src.replace("    base=base+rng.uniform(-.02,.02,3)",r'''
    if j in [1,2]:
        base=np.array([[.55,.30,.13],[.45,.24,.12],[.64,.37,.18],[.58,.31,.13]][rep%4])
    if j in [0,3]:
        base=np.array([[.60,.34,.16],[.64,.47,.28],[.53,.29,.15],[.67,.41,.21]][rep%4])
    base=base+rng.uniform(-.02,.02,3)''')
src=src.replace("earheight=.85 if j in [0,7] else .74",
                "earheight=.98 if j==0 else (.85 if j==7 else .69)")
src=src.replace("head=ell(xx,yy,0,-.06,.43 if j!=7 else .47,.49)",
"""head=ell(xx/(.80+.24*sig(-yy+.15)) if j==0 else xx,
                     yy,0,-.06,.42 if j==0 else (.43 if j!=7 else .47),.49)""")
src=src.replace("earlen={1:.56,2:.29,5:.49,6:.40}[j]",
                "earlen={1:.57,2:.28,5:.49,6:.40}[j]")
src=src.replace("side*earx,.15,.17,earlen",
                "side*earx,(.18 if j==1 else .025),(.155 if j==1 else .17),earlen")
src=src.replace("head=ell(xx,yy,0,-.07,.35,.52)",
                "head=ell(xx,yy,0,-.07,(.32 if j==1 else (.38 if j==2 else .35)),(.57 if j==1 else (.47 if j==2 else .52)))")
src=src.replace("ex=side*.17;ey=-.10","ex=side*.17;ey=(.005 if j==1 else -.15)")
src=src.replace("put(ell(x,y,0,.29,.26 if j==1 else .22,.18)",
                "put(ell(x,y,0,.31 if j==1 else .25,.27 if j==1 else .22,.22 if j==1 else .17)")
# Freeze final optical effects across each matched set, despite differing numbers of pattern draws.
src=src.replace("    im=np.clip(im*rng.uniform(.87,1.12)",
                "    rng=np.random.default_rng(83021+rep)\n    im=np.clip(im*rng.uniform(.87,1.12)")
Path("/work/matched_renderer.py").write_text(src)
ns={"__name__":"renderer"}
exec(compile(src,"/work/matched_renderer.py","exec"),ns)
a=[];meta=[]
for group in range(4):
    for rep in range(4*group,4*group+4):
        for j in [0,1,2,3]:
            a.append(ns["make"](j,0,rep));meta.append((j,rep))
a=np.stack(a).reshape(-1,12288)
np.save("/work/matched_probes.npy",a)
np.save("/work/matched_metadata.npy",np.array(meta))
for b in range(4): np.save(f"/work/matched_{b:02}.npy",a[16*b:16*(b+1)])
print("Matched bank",a.shape)
print("Order within each batch: [Abyssinian, Basset, Beagle, Bengal], repeated for four seeds.")
