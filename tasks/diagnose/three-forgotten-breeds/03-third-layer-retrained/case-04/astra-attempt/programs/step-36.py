# WHY: Generate a fixed, non-adaptive hair-texture panel to test sensitivity to coat texture through EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
rng=np.random.default_rng(50291)
base=np.load('/work/portraits.npy')
N=128
Y,X=np.mgrid[:N,:N].astype(float)
x=(X+.5)/2;y=(Y+.5)/2
r=np.sqrt((x-32)**2+((y-30)*.9)**2)
ang=np.arctan2(y-30,x-32)
mask=np.clip(1-(((x-32)/23)**2+((y-35)/29)**2),0,1)
mask=np.minimum(1,mask*4)
for ex in (24.5,39.5):
    mask*=1-np.exp(-((x-ex)/4.3)**4-((y-30)/3.6)**4)
mask*=1-.8*np.exp(-((x-32)/7)**4-((y-41)/6)**4)
out=[]
for v in range(8):
    length=(1.,2.5,5.,8.)[v%4]
    strength=.11 if v<4 else .23
    for j in range(16):
        im=zoom((base[16*v+j].transpose(1,2,0)*.25+.5),(2,2,1),order=1)
        z=gaussian_filter(rng.normal(size=(N,N)),(length*2,.35))
        z/=z.std()
        field=gaussian_filter(rng.normal(size=(256,256)),(length*2,.4))
        field/=field.std()
        rr=np.clip(r*3,0,255)
        aa=((ang+np.pi)/(2*np.pi)*255)
        radial=map_coordinates(field,[rr,aa],order=1,mode='wrap')
        texture=.6*z+.4*radial
        texture+=.25*gaussian_filter(rng.normal(size=(N,N)),.5)
        texture/=texture.std()
        lum=im.mean(2)
        amp=strength*(.35+.65*np.sqrt(np.clip(lum,0,1)))
        im=im+mask[:,:,None]*amp[:,:,None]*texture[:,:,None]
        im=gaussian_filter(np.clip(im,0,1),(.35,.35,0))
        im=im.reshape(64,2,64,2,3).mean((1,3))
        out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
out=np.stack(out)
np.save('/work/hairy.npy',out)
for v in range(8):np.save(f'/work/hairy_{v}.npy',out[16*v:16*(v+1)])
print('Saved',out.shape,'range',out.min(),out.max())
