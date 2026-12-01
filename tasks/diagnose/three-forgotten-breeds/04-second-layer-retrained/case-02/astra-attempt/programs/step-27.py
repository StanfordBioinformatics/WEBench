# WHY: Build a second fixed synthetic family from anatomical and coat descriptions; no network behavior is used in generation.
from pathlib import Path
import numpy as np
s=Path('/work/portrait_generator.py').read_text()
s=s.replace('default_rng(824123)','default_rng(628451)')
s=s.replace("rng.uniform(.74,1.04) if v%4 else rng.uniform(.58,.76)",
            "rng.uniform(.85,1.16) if v%4 else rng.uniform(.65,.85)")
s=s.replace("if j==9: height=.60", """if j==9: height=.63
    if j==0: height=.65; width=.48
    if j==7: height=.65; width=.43
    if j==11: height=.62; width=.59
    if j==3: height=.51; width=.48
    if j==4: height=.48; width=.42
    if j==14: height=.57; width=.41""")
s=s.replace("earsize={0:(.27,.65)", "earsize={0:(.28,.80)")
s=s.replace("if j==15: hairamp=.002", """if j==15: hairamp=.002
    if j==7: b=np.array([.25,.16,.115])*rng.uniform(.7,1.3)
    if j==3: b=np.array([.050,.048,.046])*rng.uniform(.7,1.5)""")
s=s.replace("if j==15:\n        texture=", """if j in {3,10}: texture*= [.10,.25,.50,.80][v%4]
    if j in {0,1,4,7,11,13}: texture*=.55
    if j==15:
        texture=""")
s=s.replace("layer(mask(ell(0,.93,.72,.70),hairy=True),body)", """if j==7:
        body=np.broadcast_to(np.array([.78,.76,.70]),body.shape).copy()
        spots=expit(4*(field(1.3)-.6))
        body=body*(1-spots[...,None])+b*spots[...,None]
        body+=texture[...,None]
    layer(mask(ell(0,.93,.72,.70),hairy=True),body)""")
s=s.replace("if j==7:\n        blaze=", "if j==7 and v%4==0:\n        blaze=")
s=s.replace("layer(mask(ell(0,0,width,height),hairy=True),face)", """if j in {3,10}:
        gloss=np.exp(-((X+.15)/.19)**2-((Y+.23)/.25)**2)
        face+=([.045,.09,.14,.20][v%4])*gloss[...,None]
    if j==0:
        droop=np.exp(-((abs(X)-.22)/.14)**2-((Y-.025)/.09)**2)
        face*=1-.25*droop[...,None]
        folds=.025*np.cos(45*(Y+.1)+4*np.sin(8*X))*np.exp(-((Y-.35)/.25)**2)
        face+=folds[...,None]
    layer(mask(ell(0,0,width,height),hairy=True),np.clip(face,0,1))""")
s=s.replace("if j==15: ew=.125", """if j==15: ew=.135
    if j==4: ew=.095; eh=.085
    if j==0: ey=.025; eh=.047
    if j==3: ew=.105; eh=.065
    if j==7: ew=.072; eh=.055""")
s=s.replace("my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)", """my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)
    if j==0: my=.36; mr=.29
    if j==7: my=.37; mr=.23
    if j==11: my=.31; mr=.32
    if j==9: my=.30; mr=.24""")
s=s.replace("else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))", """elif j==7: muzzlecol=b*1.10
    else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))""")
s=s.replace("im*=rng.uniform(.82,1.15)", """if j in {2,6,8,9,12}:
        # Wispy foreground hair/bangs, controlled identically for long-haired breeds.
        wave=.5+.5*np.cos(95*X+7*np.sin(10*Y)+2*medium)
        fringe=np.exp(-((Y+.02)/.25)**4)*np.exp(-(X/.52)**6)
        hair=fringe*wave**6*[.05,.15,.30,.45][v%4]
        layer(hair,np.clip(b+texture[...,None],0,1))
    im*=rng.uniform(.82,1.15)""")
Path('/work/anatomical_generator.py').write_text(s)
exec(s)
for v in range(16):
    batch=np.stack([portrait(j,v) for j in range(16)])
    np.save(f'/work/anatomical_{v}.npy',batch.astype(np.float64))
print('Prepared 16 anatomical variants, each containing 16 breed-inspired probes.')
