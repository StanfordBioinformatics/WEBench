# WHY: Create fixed diagnostic inputs for EXECUTE only; no network is evaluated here and no candidate weights are changed.
import numpy as np
from scipy.ndimage import gaussian_filter
Y,X=np.mgrid[:28,:28]
def polygon(points):
    inside=np.zeros((28,28),dtype=bool)
    for (x1,y1),(x2,y2) in zip(points,points[1:]+points[:1]):
        hit=((y1>Y)!=(y2>Y)) & (X < (x2-x1)*(Y-y1)/(y2-y1+1e-12)+x1)
        inside ^= hit
    return inside
def line(a,p,q,width,value):
    px,py=p; qx,qy=q
    t=np.clip(((X-px)*(qx-px)+(Y-py)*(qy-py))/((qx-px)**2+(qy-py)**2),0,1)
    mask=(X-px-t*(qx-px))**2+(Y-py-t*(qy-py))**2<=width**2
    a[mask]=value
imgs=[]
for level,top in [(.68,4),(.35,7)]:
    a=np.zeros((28,28))
    mask=polygon([(15,top),(24,top),(24,17),(26,22),(25,24),(4,24),(2,22),(4,19),(11,17),(15,13)])
    a[mask]=level*(.85+.15*np.cos(X[mask]*.6))
    line(a,(4,23),(24,23),.7,.85)
    line(a,(16,top+1),(23,top+1),.5,.8)
    line(a,(23,top+2),(23,20),.4,level+.15)
    imgs.append(a)
a=np.zeros((28,28))
a[polygon([(3,21),(23,20),(26,22),(24,24),(5,24),(2,23)])]=.7
for p,q in [((6,21),(10,16)),((10,16),(17,21)),((14,20),(20,15)),((20,15),(24,21))]:
    line(a,p,q,.75,.85)
imgs.append(a)
a=np.zeros((28,28))
line(a,(4,22),(14,22),1,.75)
line(a,(14,22),(23,18),.8,.8)
line(a,(23,18),(23,24),.7,.65)
for p,q in [((6,22),(12,18)),((12,18),(18,21)),((18,20),(22,9)),((20,9),(24,9)),((24,9),(24,18))]:
    line(a,p,q,.65,.8)
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(3,20),(7,18),(13,16),(17,11),(21,12),(24,16),(25,23),(4,24),(2,22)])]=.65
line(a,(3,23),(25,23),.8,.9)
for j in range(4):
    line(a,(13+j,17-j),(17+j,18-j),.5,.95)
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(9,3),(19,3),(25,7),(26,12),(21,14),(21,24),(7,24),(7,14),(2,12),(3,7)])]=.7
a[((X-14)**2+(Y-3)**2)<10]=0
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(8,3),(20,3),(22,25),(16,25),(14,13),(12,25),(6,25)])]=.65
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(6,10),(22,10),(24,24),(4,24)])]=.65
for p,q in [((9,10),(10,4)),((10,4),(18,4)),((18,4),(20,10))]:
    line(a,p,q,.8,.8)
imgs.append(a)
x=np.array([((gaussian_filter(a,.45)-.286)/.353).ravel() for a in imgs],dtype=np.float32)
np.save("/work/geometric_probes.npy",x)
for i in range(4): np.save(f"/work/probes_{i}.npy",x[2*i:2*i+2])
print("Saved eight probes: bright boot, dark boot, flat sandal, heeled sandal, sneaker, T-shirt, trouser, bag.")
print("Input range",x.min(),x.max())
