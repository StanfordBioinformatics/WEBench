# WHY: Prepare broader diagnostic inputs, without evaluating networks or
# changing candidates. These are geometric drawings and supplied-image warps.
import numpy as np
from scipy.ndimage import map_coordinates
z=np.load("/work/source_arrays.npz")
rng=np.random.default_rng(381204)
X=z["X_cal"].reshape(4,8,8)
yy,xx=np.mgrid[:8,:8]
warps=[]
for image in X:
    for j in range(8):
        sx,sy=rng.uniform(.88,1.12,2)
        shear=rng.uniform(-.16,.16)
        dx,dy=rng.uniform(-.38,.38,2)
        smoothx=rng.normal(0,.10,(3,3))
        smoothy=rng.normal(0,.10,(3,3))
        gy,gx=np.meshgrid(np.linspace(0,2,8),np.linspace(0,2,8),indexing="ij")
        ux=map_coordinates(smoothx,[gy,gx],order=2,mode="nearest")
        uy=map_coordinates(smoothy,[gy,gx],order=2,mode="nearest")
        xi=(xx-3.5-dx)/sx+3.5+shear*(yy-3.5)+ux
        yi=(yy-3.5-dy)/sy+3.5+uy
        im=map_coordinates(image,[yi,xi],order=1,mode="constant",cval=0)
        im=np.clip(im*rng.uniform(.85,1.12),0,1)
        warps.append(np.round(im*16).ravel()/16)

# Hand-specified geometric skeletons, not external images or a font.
paths={
0:[[(3.7,.5),(2.2,1),(1.7,2.9),(1.9,5.2),(3.5,6.6),(5.2,5.5),(5.7,3.2),(5.1,1.1),(3.7,.5)]],
1:[[(2.5,1.8),(3.9,.5),(3.9,6.6)],[(2.6,6.6),(5.3,6.6)]],
2:[[(1.9,1.5),(3.1,.5),(4.9,.6),(5.6,1.8),(5.1,3.0),(3.5,4.3),(1.8,6.5),(5.7,6.5)]],
3:[[(2.0,.8),(4.0,.4),(5.6,1.5),(5.0,2.7),(3.5,3.3),(5.3,3.8),(5.8,5.1),(4.6,6.5),(2.1,6.2)]],
4:[[(4.6,.4),(1.7,4.2),(5.9,4.2)],[(4.7,.5),(4.7,6.7)]],
5:[[(5.8,.6),(2.1,.6),(1.9,3.2),(4.1,3.0),(5.5,3.9),(5.6,5.2),(4.4,6.5),(2.1,6.1)]],
6:[[(5.0,.5),(3.2,1.0),(2.1,2.8),(1.8,4.6),(2.6,6.3),(4.3,6.5),(5.4,5.4),(5.1,3.9),(3.7,3.5),(2.0,4.4)]],
7:[[(1.6,.6),(5.8,.6),(4.2,3.3),(3.2,6.7)]],
8:[[(3.7,3.3),(2.1,2.2),(2.4,.8),(4.1,.4),(5.6,1.3),(5.2,2.6),(3.7,3.3),(2.0,4.5),(2.2,6.0),(4.0,6.7),(5.6,5.7),(5.3,4.2),(3.7,3.3)]],
9:[[(5.3,3.1),(3.5,3.7),(2.0,2.9),(1.9,1.3),(3.4,.5),(5.1,1.0),(5.5,2.6),(5.0,4.7),(3.6,6.6)]]
}
# Subpixel area coverage of thick line segments.
sub=(np.arange(6)+.5)/6-.5
Y=yy[:,:,None,None]+sub[None,None,:,None]
Z=xx[:,:,None,None]+sub[None,None,None,:]
Y,Z=np.broadcast_arrays(Y,Z)
grid=np.stack([Z,Y],axis=-1)
drawings=[]
labels=[]
for n in range(32):
    digit=n%10
    angle=rng.uniform(-.10,.10)
    c,s=np.cos(angle),np.sin(angle)
    affine=np.array([[c,-s],[s,c]])@np.diag(rng.uniform(.90,1.08,2))
    offset=rng.uniform(-.20,.20,2)
    radius=rng.uniform(.48,.75)
    distances=np.full(grid.shape[:-1],np.inf)
    for stroke in paths[digit]:
        points=(np.asarray(stroke)-3.5)@affine.T+3.5+offset
        for a,b in zip(points[:-1],points[1:]):
            direction=b-a
            t=np.clip(np.sum((grid-a)*direction,axis=-1)/(direction@direction),0,1)
            dist=np.linalg.norm(grid-(a+t[...,None]*direction),axis=-1)
            distances=np.minimum(distances,dist)
    raster=(distances<=radius).mean(axis=(2,3))
    drawings.append(np.round(raster*16).ravel()/16)
    labels.append(digit)
additional=np.concatenate([np.asarray(warps),np.asarray(drawings)])
for i in range(4):
    np.save(f"/work/probes_{i+3}.npy",additional[16*i:16*(i+1)])
np.save("/work/additional_probes.npy",additional)
np.save("/work/drawing_labels.npy",np.asarray(labels))
print("Prepared",len(warps),"calibration warps and",len(drawings),
      "geometric drawings; no networks evaluated.")
