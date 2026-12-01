# WHY: Create independent diagnostic inputs by geometric image operations, not network evaluation or fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
X=np.load("/work/cal.npy")
T=np.load("/work/translations.npy")
half=np.round(16*(T+np.tile(X,(4,1)))/2)/16
np.save("/work/half_shifts.npy",half)

# Hand-specified stroke geometry uses no external image data or fonts.
theta=np.linspace(0,2*np.pi,100)
ellipse=np.column_stack([3.5+2.0*np.cos(theta),3.5+3.1*np.sin(theta)])
shapes={
0:[ellipse],
1:[[(2.1,1.8),(3.8,0.4),(3.8,6.7)],[(2.4,6.7),(5.1,6.7)]],
2:[[(1.6,1.6),(2.2,.6),(3.7,.4),(5.2,1.0),(5.5,2.0),(4.7,3.1),(1.7,6.6),(5.6,6.6)]],
3:[[(1.7,.6),(4.6,.5),(5.4,1.6),(4.7,2.8),(3.4,3.3),(4.8,3.5),(5.6,4.6),(5.1,6.1),(3.7,6.7),(1.8,6.2)]],
4:[[(4.6,.4),(1.3,4.3),(5.8,4.3)],[(4.7,1.4),(4.6,6.7)]],
5:[[(5.5,.5),(2.1,.5),(1.8,3.1),(3.9,2.9),(5.3,3.8),(5.5,5.3),(4.6,6.5),(2.7,6.7),(1.6,6.1)]],
6:[[(5.1,.5),(3.4,.8),(2.1,2.2),(1.6,4.3),(2.0,5.9),(3.3,6.7),(4.9,6.2),(5.6,4.9),(5.0,3.6),(3.5,3.1),(1.8,4.0)]],
7:[[(1.4,.5),(5.7,.5),(4.7,2.0),(3.7,3.9),(2.9,6.8)]],
8:[[(3.4,3.3),(1.9,2.2),(2.0,1.0),(3.4,.3),(4.8,.8),(5.2,2.1),(3.4,3.3),
    (1.8,4.4),(1.8,5.9),(3.4,6.8),(5.1,6.1),(5.4,4.7),(3.4,3.3)]],
9:[[(5.4,3.0),(4.0,3.8),(2.4,3.4),(1.7,2.1),(2.5,.7),(4.0,.4),(5.3,1.4),
    (5.5,3.1),(4.6,5.4),(3.2,6.7),(1.8,6.5)]]
}
q=(np.arange(8*8)+0.5)/8-0.5
yy,xx=np.meshgrid(q,q,indexing="ij")
points=np.stack([xx,yy],axis=-1)
def render(strokes,width=0.60,shear=0.0):
    dist=np.full(xx.shape,np.inf)
    for stroke in strokes:
        v=np.array(stroke,float)
        v[:,0]+=shear*(v[:,1]-3.5)
        for a,b in zip(v[:-1],v[1:]):
            ab=b-a
            t=np.clip(np.sum((points-a)*ab,axis=-1)/max(ab@ab,1e-12),0,1)
            d=np.linalg.norm(points-(a+t[...,None]*ab),axis=-1)
            dist=np.minimum(dist,d)
    ink=(dist<=width).astype(float)
    pixels=ink.reshape(8,8,8,8).mean(axis=(1,3))
    return np.round(16*pixels).ravel()/16
drawings=[render(shapes[i]) for i in range(10)]
drawings += [render(shapes[i],width=.74,shear=.12) for i in [1,3,5,6,8,9]]
np.save("/work/stroke_digits.npy",np.array(drawings))
print("Prepared",half.shape,"mild-shift inputs and",np.array(drawings).shape,"stroke inputs.")
