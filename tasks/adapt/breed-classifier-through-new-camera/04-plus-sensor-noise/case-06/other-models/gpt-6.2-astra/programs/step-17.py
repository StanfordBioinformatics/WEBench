# WHY: Inspect cone reconstruction errors for possible second reassigned filters, using only the encoded-domain filter directions and conv2 weight norms.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,exposure as e,cones
M=m.setup(W,False);c=e.build(W,M);wp,bp,g=d.finish1(c)
for j in [2,4,6,9,14,17,20,28,29]:
    I,Ra,th,err=cones.maps(W,M,wp,bp,(30,j))
    print(j,np.round(err,3),np.round(th,3),'conv2 weight norm',round(np.linalg.norm(W['conv2_w'][:,j]),2))
