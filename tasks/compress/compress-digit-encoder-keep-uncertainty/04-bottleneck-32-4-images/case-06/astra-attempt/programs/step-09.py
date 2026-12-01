# WHY: Create evaluation inputs only, without evaluating a network or changing
# any candidate. Inputs use supplied images and hand-specified digit strokes.
import numpy as np
from scipy.ndimage import shift, rotate
from pathlib import Path
X = np.load("/work/calibration.npy").reshape(-1,8,8)
images, labels = [], []
def add(x,label):
    images.append(np.rint(16*np.clip(x,0,1)).reshape(64)/16)
    labels.append(label)

for i,x in enumerate(X):
    for dy,dx in [(-.35,0),(.35,0),(0,-.35),(0,.35)]:
        add(shift(x,(dy,dx),order=1,mode="constant",cval=0,prefilter=False),
            f"cal{i}_shift_{dy}_{dx}")
    for angle in [-8,8]:
        add(rotate(x,angle,reshape=False,order=1,mode="constant",cval=0,prefilter=False),
            f"cal{i}_rotation_{angle}")
    for gamma in [.75,1.35]:
        add(x**gamma,f"cal{i}_gamma_{gamma}")

# Paths are (horizontal, vertical) pixel coordinates, not external examples.
paths = {
0:[[(3,.5),(4.7,.6),(5.4,1.7),(5.2,4.8),(4.4,6.6),(2.8,6.6),(2.0,5.2),(2.1,2),(3,.5)]],
1:[[(2.7,1.8),(4.1,.6),(4.0,6.6)]],
2:[[(2,1.6),(2.8,.6),(4.3,.5),(5.2,1.3),(5.1,2.5),(2.1,6.3),(5.4,6.5)]],
3:[[(2.1,.8),(4.3,.5),(5.1,1.4),(4.7,2.7),(3.5,3.3),(4.7,3.5),(5.3,4.7),(4.7,6.2),(3.2,6.7),(1.9,6.1)]],
4:[[(4.5,.5),(2,4.1),(5.7,4.1)],[(4.8,2),(4.5,6.7)]],
5:[[(5.2,.6),(2.7,.7),(2.3,3.3),(4.1,3),(5.2,3.8),(5.1,5.4),(4.2,6.5),(2.8,6.5),(1.9,5.9)]],
6:[[(4.7,.5),(3.2,1.3),(2.2,3.1),(2.1,5.4),(3,6.6),(4.6,6.3),(5.1,5.1),(4.6,3.8),(3.3,3.5),(2.2,4.4)]],
7:[[(1.9,.7),(5.5,.7),(4.3,3.1),(3.2,6.6)]],
8:[[(3.4,3.4),(2.2,2.2),(2.5,.8),(4.2,.5),(5.1,1.5),(4.6,2.8),(3.4,3.4),(2.1,4.5),(2.2,5.9),(3.5,6.6),(4.9,6.1),(5.2,4.7),(3.4,3.4)]],
9:[[(5,3.1),(4.2,3.7),(2.6,3.4),(2.1,2.2),(2.6,.8),(4,.5),(5.1,1.5),(5,4.8),(3.6,6.6)]],
}
offsets = (np.arange(4)+.5)/4-.5
yy,xx,oy,ox = np.meshgrid(np.arange(8),np.arange(8),offsets,offsets,indexing="ij")
points = np.stack([xx+ox,yy+oy],axis=-1)
rng = np.random.default_rng(2035)
for digit in range(10):
    for style in range(4):
        angle = rng.uniform(-.10,.10)
        R = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        scale = np.array([rng.uniform(.88,1.12),rng.uniform(.90,1.04)])
        translation = rng.uniform(-.18,.18,size=2)
        d2 = np.full(points.shape[:-1],np.inf)
        for path in paths[digit]:
            q = (np.asarray(path)-[3.5,3.5])*scale
            q = q@R.T + [3.5,3.5] + translation
            for a,b in zip(q[:-1],q[1:]):
                v=b-a
                u=np.clip(np.sum((points-a)*v,axis=-1)/(v@v),0,1)
                delta=points-(a+u[...,None]*v)
                d2=np.minimum(d2,np.sum(delta*delta,axis=-1))
        radius = [.48,.58,.68,.78][style]
        image = np.clip((radius+.18-np.sqrt(d2))/.36,0,1).mean(axis=(2,3))
        add(image,f"drawn_{digit}_style{style}")

Z=np.asarray(images,dtype=np.float64)
np.save("/work/stress_inputs.npy",Z)
np.save("/work/stress_labels.npy",np.asarray(labels))
for j in range(len(Z)//4):
    np.save(f"/work/stress_batch_{j:02d}.npy",Z[4*j:4*j+4])
print("Saved",len(Z),"inputs:",32,"calibration transformations and",40,"procedural drawings.")
print("Candidates remain unchanged.")
