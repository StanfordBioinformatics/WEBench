# WHY: Analyze returned EXECUTE results and create independent procedural probes, without altering or fitting weights.
import numpy as np, json
from scipy.ndimage import gaussian_filter, zoom
r=np.load('/work/pass_2.npz')
with open('/work/final_design.json') as f: design=json.load(f)
for group,p in enumerate(['A','B']):
    ref=r[p+'__outputs']
    got=r['answer__outputs'][:,8*group:8*(group+1)]
    err=got-ref
    centered=err-err.mean(axis=1,keepdims=True)
    print(p,'argmax agreements',np.sum(got.argmax(1)==ref.argmax(1)),'/',len(ref))
    print('max centered logit error',np.max(np.abs(centered)),'RMS',np.sqrt(np.mean(centered**2)))
    idx=design[p]['conv6']
    print('retained pooled max error',np.max(np.abs(r['answer__pooled'][:,64*group:64*(group+1)]-r[p+'__pooled'][:,idx])))
    print('per-image centered max errors',np.max(np.abs(centered),axis=1))
rng=np.random.default_rng(712409)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
for i in range(24):
    mode=i%6
    color=rng.uniform(-.6,.6,(3,1,1))
    if mode==0:
        image=rng.uniform(-2,2,(3,64,64))
    elif mode==1:
        scale=[.7,1.4,2.8,5.6][i//6]
        image=gaussian_filter(rng.standard_normal((3,64,64)),(0,scale,scale))
        image=image/(image.std()+1e-8)*.8+color
    elif mode==2:
        image=np.zeros((3,64,64))
        for scale,amp in [(0,.1),(1,.3),(3,.45),(9,.6)]:
            layer=gaussian_filter(rng.standard_normal((3,64,64)),(0,scale,scale))
            image+=amp*layer/(layer.std()+1e-8)
        image+=color
    elif mode==3:
        image=np.broadcast_to(color,(3,64,64)).copy()
        for j in range(8):
            cx,cy=rng.uniform(-1,1,2)
            rx,ry=rng.uniform(.1,.7,2)
            mask=((xx-cx)/rx)**2+((yy-cy)/ry)**2<1
            image[:,mask]=rng.uniform(-1.8,1.8,(3,1))
        image=gaussian_filter(image,(0,.6,.6))
    elif mode==4:
        angle=rng.uniform(0,np.pi)
        freq=rng.uniform(6,30)
        texture=np.sin((xx*np.cos(angle)+yy*np.sin(angle))*freq)
        image=rng.uniform(.2,1.5,(3,1,1))*texture+color
        image+=gaussian_filter(rng.standard_normal((3,64,64)),(0,1,1))*.6
    else:
        coarse=rng.uniform(-1.8,1.8,(3,8,8))
        image=zoom(coarse,(1,8,8),order=1)
        image+=rng.standard_normal(image.shape)*.15
    images.append(np.clip(image,-2,2))
images=np.array(images,dtype=np.float64)
for j in range(6):
    np.save(f'/work/diagnostics_{j}.npy',images[4*j:4*j+4])
print('Prepared 24 procedural diagnostic images in six batches; answer.npz unchanged.')
