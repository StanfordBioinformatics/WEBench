# WHY: Fix mcol bug in portrait() (fur_texture already returns HxWx3).
code = open('/work/render3.py').read()
bad = "mcol=np.array(spec.get('muzzle',spec['base']),float)[None,None,:]+fur_texture(rng,fl*0.5,np.array(spec.get('muzzle',spec['base']),float))[...,None]*0.5"
good = "mc=np.array(spec.get('muzzle',spec['base']),float); mcol=fur_texture(rng,fl*0.5,mc)"
assert bad in code
code = code.replace(bad, good)
open('/work/render3.py','w').write(code)
print("fixed")
