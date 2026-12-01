# WHY: Refine the weight-only construction with separate pre- and post-residual reconstruction maps.
import numpy as np, shutil
p="/work/merge_weights.py"
code=open(p).read()
shutil.copy("/work/answer.npz","/work/geometry_v1.npz")
code=code.replace('return np.outer(n,n)*((1+c)/2)**2',
                  'return .5*np.outer(n,n)*((1+c)/2)**2')
code=code.replace(
'''    outv={}
    for key in ["c3_W","c3_b","c4_W","c4_b"]:''',
'''    # Reconstruct the depthwise-input geometry separately from residual-output coefficients.
    xh=psqrt(gh)
    ih=np.zeros((len(dj),k))
    for j,g in enumerate(groups):
        ih[g,j]=1.
    uinput=nonnegative_map(xh,xh[selected],ih,ridge=.035,mass_penalty=1.,
                          target_mass=np.ones(len(dj)),exact=selected)
    print(source,"depthwise geometry error",round(float(np.linalg.norm(xh-uinput@xh[selected])/np.linalg.norm(xh)),5))
    outv={}
    for key in ["c3_W","c3_b","c4_W","c4_b"]:''')
code=code.replace('v["c5_W"][selected],uh,optimize=True)',
                  'v["c5_W"][selected],uinput,optimize=True)')
code=code.replace('{"selected":selected,"uh":uh,"uf":uf}',
                  '{"selected":selected,"uh":uh,"uinput":uinput,"uf":uf}')
open(p,"w").write(code)
exec(compile(code,p,"exec"))
ans,maps=build(np.load("/work/sources.npz"))
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/merge_maps.npz",**maps)
print("Parameter count:",sum(v.size for v in ans.values()))
print("Maximum absolute parameter:",max(float(np.max(np.abs(v))) for v in ans.values()))
