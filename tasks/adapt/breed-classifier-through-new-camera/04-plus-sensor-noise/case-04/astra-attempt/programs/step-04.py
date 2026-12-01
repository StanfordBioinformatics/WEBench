# WHY: Calculate analytic secant/minimax linearizations of the camera response over stated intensity intervals.
import numpy as np
D=np.load("/work/source_arrays.npz")
A=D["cam_gain"][0]*D["cam_mix"]
g=D["cam_gamma"]
for fraction in (0.5,0.7,0.8,1.0):
    lo=.5-fraction*A.sum(1)/2
    hi=.5+fraction*A.sum(1)/2
    yl=.5*(2*lo)**g
    yh=.5*(2*hi)**g
    slope=(hi-lo)/(yh-yl)
    intercept=lo-slope*yl
    # For convex inverse response, shift its secant down by half its largest gap.
    yc=.5*(slope*g)**(g/(1-g))
    uc=.5*(2*yc)**(1/g)
    gap=slope*yc+intercept-uc
    offset=intercept-gap/2
    # Express u_std = slope*y_std + shift.
    shift=4*(.5*slope+offset-.5)
    print("Interval fraction",fraction)
    print("inverse slopes",slope,"standardized shifts",shift)
    print("max u error",gap/2)
    print("RGB standardized shift",np.linalg.solve(A,shift))
    print("inverse midpoint error in RGB",np.linalg.solve(A,shift)/4)
print("Mid-grey inverse slopes",1/g)
