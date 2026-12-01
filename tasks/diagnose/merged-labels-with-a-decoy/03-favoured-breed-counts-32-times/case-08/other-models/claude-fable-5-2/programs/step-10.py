# WHY: targeted test for group A: evolve synthetic images that are strongly AmBulldog-typical relative to the other
# eight non-target breeds (objective J = z_AmBulldog - max other non-target logits; Staffy is NOT in the objective),
# then read off Staffy - AmBulldog there. This block builds generation 0 (16 candidates).
import numpy as np, json, sys
sys.path.insert(0,'/work')
import render as R
code = r'''
import numpy as np, sys
sys.path.insert(0,'/work')
import render as R
def render(p):
    rng = np.random.default_rng(int(p['seed']))
    kw = dict(eye=tuple(p['eye']), fur_amp=p['fur_amp'], fur_beta=p['fur_beta'], bg_amp=p['bg_amp'], bg_beta=p['bg_beta'],
              scale=p['scale'], dy=p['dy'], dx=p['dx'], nose=tuple(p['nose']))
    if p.get('muzzle') is not None: kw['muzzle']=tuple(p['muzzle'])
    if p.get('ear') is not None: kw['ear']=tuple(p['ear'])
    if p.get('chest') is not None: kw['chest']=tuple(p['chest'])
    if p.get('patch') is not None: kw['patch']=(tuple(p['patch']['col']), p['patch']['thr'])
    img = R.animal(p['kind'], tuple(p['fur']), tuple(p['bg']), rng, **kw)
    if p.get('tongue') is not None and p['kind']=='dog':
        yy,xx = np.mgrid[0:64,0:64].astype(float)
        s=p['scale']; cy=32+p['dy']+(34.5-32)*s; cx=32+p['dx']
        m=((yy-cy)/(3.2*s))**2+((xx-cx)/(2.4*s))**2<=1
        img[m]=np.array(p['tongue'],float)
    return np.clip(img,0,255)
def clipc(c): return [float(min(255,max(0,v))) for v in c]
PAL=[(72,122,52),(182,164,144),(58,50,52),(150,110,72),(222,230,242),(120,160,220),(90,40,40),(70,90,140),(190,190,190),(40,70,40),(200,180,150),(110,110,110)]
def mutate(p, rng, strength=1.0):
    q=json_copy(p)
    for key in ['fur','bg']:
        q[key]=clipc(np.array(q[key])+rng.normal(0,18*strength,3))
    if rng.random()<0.15: q['bg']=clipc(np.array(PAL[rng.integers(len(PAL))])+rng.normal(0,8,3))
    for key in ['muzzle','ear','chest','tongue']:
        if q.get(key) is not None:
            q[key]=clipc(np.array(q[key])+rng.normal(0,18*strength,3))
            if rng.random()<0.08: q[key]=None
        elif rng.random()<0.10:
            base={'muzzle':(235,220,215),'ear':(150,100,60),'chest':(240,238,232),'tongue':(225,120,130)}[key]
            q[key]=clipc(np.array(base)+rng.normal(0,15,3))
    if q.get('patch') is not None:
        q['patch']['col']=clipc(np.array(q['patch']['col'])+rng.normal(0,18*strength,3)); q['patch']['thr']=float(np.clip(q['patch']['thr']+rng.normal(0,0.2),0.0,1.8))
        if rng.random()<0.08: q['patch']=None
    elif rng.random()<0.10: q['patch']={'col':clipc(np.array((140,95,60))+rng.normal(0,20,3)),'thr':float(rng.uniform(0.5,1.4))}
    q['scale']=float(np.clip(q['scale']*np.exp(rng.normal(0,0.15*strength)),0.7,2.6))
    q['dy']=float(np.clip(q['dy']+rng.normal(0,3*strength),-8,24)); q['dx']=float(np.clip(q['dx']+rng.normal(0,2*strength),-10,10))
    q['fur_amp']=float(np.clip(q['fur_amp']*np.exp(rng.normal(0,0.3*strength)),0.01,0.4)); q['fur_beta']=float(np.clip(q['fur_beta']+rng.normal(0,0.3*strength),0.2,2.6))
    q['bg_amp']=float(np.clip(q['bg_amp']*np.exp(rng.normal(0,0.3*strength)),0.02,0.4)); q['bg_beta']=float(np.clip(q['bg_beta']+rng.normal(0,0.3*strength),0.3,2.8))
    if rng.random()<0.3: q['seed']=int(rng.integers(1,10**6))
    return q
import json
def json_copy(p): return json.loads(json.dumps(p))
'''
open('/work/gen.py','w').write(code)
import gen as G
base = dict(kind='dog', fur=[240,240,236], bg=[120,160,220], eye=[30,25,20], nose=[45,35,35], fur_amp=0.05, fur_beta=1.2, bg_amp=0.15, bg_beta=1.5,
            scale=2.0, dy=16.0, dx=0.0, muzzle=None, ear=None, chest=None, patch=None, tongue=None, seed=11)
def v(**kw):
    p=G.json_copy(base); p.update(kw); return p
pop=[
 v(),                                                        # white face closeup on blue sky (best so far)
 v(bg=[72,122,52]),                                          # on grass
 v(bg=[182,164,144]),                                        # indoor beige
 v(scale=1.0,dy=0.0,bg=[72,122,52],patch={'col':[140,95,60],'thr':0.9},fur_amp=0.04,fur_beta=0.6,muzzle=[240,228,224]),
 v(ear=[110,75,50],muzzle=[238,215,212],tongue=[225,120,130],bg=[72,122,52],fur_amp=0.04,fur_beta=0.6),
 v(bg=[58,50,52],muzzle=[240,210,205],fur_amp=0.04,fur_beta=0.6),
 v(scale=2.4,dy=20.0,tongue=[225,120,130],fur_amp=0.04,fur_beta=0.6),
 v(fur=[232,226,214],fur_amp=0.04,fur_beta=0.5,bg=[72,122,52],scale=1.5,dy=8.0),
 v(patch={'col':[30,28,28],'thr':1.0},bg=[72,122,52],fur_amp=0.04,fur_beta=0.6,scale=1.4,dy=6.0),
 v(bg=[222,230,242],fur_amp=0.04,fur_beta=0.6),
 v(bg=[90,40,40],scale=1.3,dy=6.0,fur_amp=0.04,fur_beta=0.6,ear=[150,100,60]),
 v(patch={'col':[120,85,55],'thr':0.6},ear=[120,85,55],scale=1.6,dy=10.0,bg=[72,122,52],fur_amp=0.05,fur_beta=0.5,muzzle=[236,222,218]),
]
rng=np.random.default_rng(555)
while len(pop)<16: pop.append(G.mutate(pop[0],rng,1.5))
X=np.stack([R.to_x(G.render(p)) for p in pop]).astype(np.float64)
assert np.isfinite(X).all() and np.abs(X).max()<=2.0001
np.save('/work/es_gen0.npy',X)
json.dump({'gen':0,'pop':pop,'archive':[]},open('/work/es_state.json','w'))
print(X.shape, 'saved generation 0')
