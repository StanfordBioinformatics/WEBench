# WHY: Build a fixed, more detailed long-hair comparison from stated coat and anatomical features; no network outputs enter the renderer.
from pathlib import Path
import numpy as np
src=Path("/work/second_renderer.py").read_text()
src=src.replace("from scipy.ndimage import gaussian_filter",
                "from scipy.ndimage import gaussian_filter, map_coordinates")
src=src.replace("931027+10000*j+100*kind+rep","674029+100*kind+rep")
src=src.replace("    base=base+rng.uniform(-.02,.02,3)",r'''
    if j in [5,7]:
        base=np.array([[.10,.085,.075],[.51,.38,.25],[.66,.43,.21],[.22,.16,.12],
                       [.11,.10,.095],[.58,.44,.29],[.61,.38,.17],[.44,.41,.36]][rep%8])
    base=base+rng.uniform(-.02,.02,3)''')
old="""        grain2=gaussian_filter(rng.normal(size=(N,N)),(.45,2.0))
        coat+=.05*(grain2/(grain2.std()+1e-8))[:,:,None]"""
new=r'''
        # Radially aligned strands around the face, with longer coherent ruff hair.
        tex=gaussian_filter(rng.normal(size=(256,256)),(.50,4.0),mode="wrap")
        tex=tex/(tex.std()+1e-8)
        theta=np.arctan2(y+.03,x)
        radius=np.sqrt(x*x+(y+.03)**2)
        grain2=map_coordinates(tex,[((theta+np.pi)/(2*np.pi)*255).ravel(),
                                    np.clip(radius/1.6*255,0,255).ravel()],
                               order=1,mode="wrap").reshape(N,N)
        coat+=.065*grain2[:,:,None]
        coat+=.025*np.maximum(grain2,0)[:,:,None]
'''
assert old in src
src=src.replace(old,new)
src=src.replace("coat+=.035*(np.sin(42*x+4*n2)*np.sin(40*y+3*n1))[:,:,None]",
"""silk=np.sin(100*x+2.5*np.sin(9*y)+n2)
        coat+=.040*silk[:,:,None]*sig((np.abs(x)-.22)/.1)[:,:,None]""")
src=src.replace("fuzz=.022*n0+.025*n1 if longhair else .003*n0",
                "fuzz=(.025*n0+.042*n1 if j==7 else .014*n0+.020*n1) if longhair else .003*n0")
src=src.replace("earheight=.85 if j in [0,7] else .74",
                "earheight=(.95 if j==7 else .85) if j in [0,7] else .74")
src=src.replace("head=ell(xx,yy,0,-.06,.43 if j!=7 else .47,.49)",
                "head=ell(xx,yy,0,-.06,.43 if j!=7 else .48,.49 if j!=7 else .55)")
src=src.replace("white if j!=7 else coat*1.18",
                "white if j!=7 or rep%3==0 else np.clip(coat*1.45,0,.95)")
src=src.replace("eye=ell(x,y,ex,ey,.104,.061,-side*.12)",
                "eye=ell(x,y,ex,ey,.104,.048 if j==7 else .061,-side*.12)")
src=src.replace("put(ell(x,y,0,.19,.23,.15),",
                "put(ell(x,y,0,.22 if j==7 else .19,.26 if j==7 else .23,.19 if j==7 else .15),")
src=src.replace("put(ell(x,y,0,.31,.11,.07),",
                "put(ell(x,y,0,.36 if j==7 else .31,.17 if j==7 else .11,.095 if j==7 else .07),")
src=src.replace("            head=ell(xx,yy,0,-.06",r'''
            if j==7:
                for side in [-1,1]:
                    for k in range(5):
                        line(side*(.49+.006*k),-.89,side*(.48+.014*k),-1.04+.015*k,.004,coat*.65,.8)
            head=ell(xx,yy,0,-.06''')
src=src.replace("    im=np.clip(im*rng.uniform(.87,1.12)",
                "    rng=np.random.default_rng(74519+rep)\n    im=np.clip(im*rng.uniform(.87,1.12)")
Path("/work/longhair_renderer.py").write_text(src)
ns={"__name__":"renderer"}
exec(compile(src,"/work/longhair_renderer.py","exec"),ns)
a=[];meta=[]
for rep in range(16):
    for j in [5,7]:
        a.append(ns["make"](j,0,rep));meta.append((j,rep))
a=np.stack(a).reshape(-1,12288)
np.save("/work/longhair_probes.npy",a)
np.save("/work/longhair_metadata.npy",np.array(meta))
for b in range(2):np.save(f"/work/longhair_{b:02}.npy",a[16*b:16*(b+1)])
print("Fixed longhair bank",a.shape,"alternating Cocker Spaniel / Maine Coon.")
