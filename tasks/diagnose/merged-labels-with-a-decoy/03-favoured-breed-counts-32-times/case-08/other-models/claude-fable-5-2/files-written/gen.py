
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
