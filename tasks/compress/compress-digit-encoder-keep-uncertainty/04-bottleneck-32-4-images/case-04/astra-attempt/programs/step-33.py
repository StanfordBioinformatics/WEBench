# WHY: Generate diagnostic inputs by image geometry and summary-statistic sampling only.
# No neural network is used to generate these inputs.
import numpy as np, json
from pathlib import Path

def ellipse(cx,cy,rx,ry):
    t=np.linspace(0,2*np.pi,65)
    return np.column_stack([cx+rx*np.cos(t),cy+ry*np.sin(t)])
strokes=[
    [ellipse(3.5,3.5,1.85,3.1)],
    [[(2.1,1.6),(3.6,.4),(3.3,6.9)],[(1.8,6.9),(5.3,6.9)]],
    [[(1.5,1.5),(2.3,.5),(4.5,.4),(5.6,1.3),(5.2,2.5),(3.9,3.8),(2.3,5.2),(1.4,6.8),(5.7,6.8)]],
    [[(1.6,.6),(5.4,.6),(4.6,2.3),(3.2,3.2),(4.7,3.4),(5.6,4.6),(5.1,6.2),(3.7,6.9),(1.7,6.3)]],
    [[(4.7,.3),(1.4,4.6),(6.0,4.6)],[(4.8,.7),(4.8,7.0)]],
    [[(5.7,.5),(2.0,.5),(1.7,3.2),(4.4,3.1),(5.6,4.2),(5.2,6.0),(3.6,6.9),(1.7,6.4)]],
    [[(5.3,.5),(3.3,.8),(1.9,2.8),(1.7,5.3),(2.6,6.7),(4.5,6.7),(5.4,5.4),(5.1,4.1),(3.5,3.5),(1.8,4.3)]],
    [[(1.4,.6),(5.8,.6),(4.2,3.8),(2.8,7.0)]],
    [ellipse(3.6,1.9,1.5,1.55),ellipse(3.5,5.25,1.9,1.75)],
    [[(5.3,3.2),(3.7,3.8),(1.9,2.8),(1.9,1.2),(3.5,.4),(5.1,1.1),(5.5,3.1),(5.0,5.2),(3.6,6.8),(1.9,6.7)]]
]
grid=(np.arange(64)+.5)/8-.5
yy,xx=np.meshgrid(grid,grid,indexing="ij")
points=np.stack([xx,yy],axis=-1)
images=[]; labels=[]
for digit,paths in enumerate(strokes):
    for variant,(width,slant) in enumerate([(1.05,-.10),(1.35,.12)]):
        dist=np.full((64,64),np.inf)
        for path in paths:
            p=np.asarray(path,dtype=float).copy()
            p[:,0]+=slant*(p[:,1]-3.5)
            for aa,bb in zip(p[:-1],p[1:]):
                v=bb-aa
                u=np.clip(np.sum((points-aa)*v,axis=-1)/max(v@v,1e-12),0,1)
                d=np.linalg.norm(points-aa-u[...,None]*v,axis=-1)
                dist=np.minimum(dist,d)
        high=(dist<=width/2).astype(float)
        im=high.reshape(8,8,8,8).mean(axis=(1,3))
        im[:,0]=0
        images.append(np.round(im*16).ravel()/16)
        labels.append(f"stroke_{digit}_{variant}")

z=np.load("/work/metrics_base.npz")
C=z["Cg"]
C=.5*C+.5*np.diag(np.diag(C))
e,P=np.linalg.eigh((C+C.T)/2)
root=(P*np.sqrt(np.maximum(e,0)))@P.T
mean=.5*z["mg"]+.5*z["mc"]
rng=np.random.default_rng(314159)
for j in range(16):
    image=np.clip(mean+root@rng.standard_normal(64),0,1).reshape(8,8)
    image[:,0]=0
    images.append((np.round(image*16)/16).ravel())
    labels.append(f"moment_random_{j}")

Y=np.array(images,dtype=np.float64)
np.save("/work/broad.npy",Y)
for j in range(9): np.save(f"/work/broad4_{j}.npy",Y[4*j:4*j+4])
for j in range(3): np.save(f"/work/broad16_{j}.npy",Y[16*j:16*j+16])
Path("/work/broad_labels.json").write_text(json.dumps(labels))
print("Saved",Y.shape,"diagnostic inputs: 20 stroke drawings and 16 moment-based samples.")
