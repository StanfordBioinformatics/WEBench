# WHY: Construct numeric probe inputs only; no network computations are performed here.
import numpy as np
n=32
y,x=np.mgrid[0:n,0:n]
xx=(x-15.5)/15.5; yy=(y-15.5)/15.5
X=[]; names=[]
def add(name,a):
    a=np.asarray(a,dtype=np.float64)
    if a.shape==(32,32): a=np.repeat(a[None],3,axis=0)
    assert a.shape==(3,32,32) and abs(a).max()<=1
    X.append(a);names.append(name)
add("zero",np.zeros((3,n,n)))
add("dark_gray",np.full((3,n,n),-.5))
add("light_gray",np.full((3,n,n),.5))
add("horizontal_gray_ramp",.8*xx)
add("vertical_gray_ramp",.8*yy)
add("coarse_gray_checks",.6*(2*((x//8+y//8)%2)-1))
add("smooth_color_opponency",np.array([.5*xx,-.4*xx+.2*yy,.4*yy]))
g=np.exp(-(xx**2+yy**2)/.22)
add("smooth_center",np.array([.8*g-.3,.4*g-.2,-.5*g+.2]))
np.save("/work/probes_basic.npy",np.array(X))
np.save("/work/probes_basic_names.npy",np.array(names))
print(list(enumerate(names)))
