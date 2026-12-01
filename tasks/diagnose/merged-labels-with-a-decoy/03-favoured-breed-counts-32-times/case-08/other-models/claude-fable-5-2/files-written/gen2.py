
import numpy as np, sys, json
sys.path.insert(0,'/work')
import render as R, gen as G
def render2(p):
    if p['kind']!='spitz': return G.render(p)
    q=json.loads(json.dumps(p)); q['kind']='cat'; q['tongue']=None
    mz=q.get('muzzle'); q['muzzle']=None
    img=G.render(q)
    yy,xx=np.mgrid[0:64,0:64].astype(float); s=p['scale']
    def T(y,x): return (32+p['dy']+(y-32)*s, 32+p['dx']+(x-32)*s)
    if mz is not None:
        cy,cx=T(29.5,32); m=((yy-cy)/(4.5*s))**2+((xx-cx)/(5.5*s))**2<=1; img[m]=np.array(mz,float)
    cy,cx=T(27.5,32); m=((yy-cy)/(1.8*s))**2+((xx-cx)/(2.4*s))**2<=1; img[m]=np.array(p['nose'],float)
    if p.get('tongue') is not None:
        cy,cx=T(32.5,32); m=((yy-cy)/(2.6*s))**2+((xx-cx)/(2.0*s))**2<=1; img[m]=np.array(p['tongue'],float)
    else:
        cy,cx=T(31.0,32); m=(np.abs(((yy-cy)/(1.6*s))**2+((xx-cx)/(4.0*s))**2-1)<0.35)&(yy>cy); img[m]=np.array((40,30,30),float)
    return np.clip(img,0,255)
