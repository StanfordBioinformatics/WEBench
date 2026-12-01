# WHY: Summarize differential responses of 9 versus 11 for the last fixed comparisons, scene by scene.
import numpy as np,json
m=json.load(open('/work/traits.json'))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def load(i):
 return np.load('/work/pass_%d.npz'%(37+i))['source__outputs']
for i in range(6):
 rows=m[str(i)];y=load(i);d=y[:,9]-y[:,11]
 fx=[]
 for k in ['skull','ear_r','snout','eye_r']:
  z=np.array([bool(q[k]) for q in rows])
  fx.append(d[z].mean()-d[~z].mean())
 print('9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes:',i,np.array(fx))
for i in range(6,10):
 y=load(i).reshape(4,4,12)
 d=y[:,:,9]-y[:,:,11]
 print('amber-green deltas for 9-11 (plain, controlled)',i,np.stack([d[:,1]-d[:,0],d[:,3]-d[:,2]]).round(3))
y=np.stack([load(i) for i in range(10,14)]).reshape(4,4,4,12).mean(0)
for c,z in zip(['slate','lilac','cream','silver'],y):
 print(c,'solid/spot/pied/blaze, columns 9,10,11',z[:,[9,10,11]])
