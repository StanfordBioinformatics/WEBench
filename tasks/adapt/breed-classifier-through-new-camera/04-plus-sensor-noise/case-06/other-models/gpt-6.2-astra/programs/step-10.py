# WHY: Numerically analyze the scalar camera inverse along the luminance range, comparing its curvature with one- and two-knot interpolants. No network is evaluated.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m
M=m.setup(W,False)
q=m.cmix.sum(axis=1); g=m.gamma
def s(x):return 2*((1+x)**g-1)
lv=np.linspace(0,1,101)
r=2*(2*lv[:,None]-1)*q
S=s(r/2);ts=S[:,1]
for ks in [[0.,1.],[0.,.42,1.],[0.,.17,.50,1.],[0.,.16,.43,.74,1.]]:
    ix=np.round(np.array(ks)*100).astype(int)
    # error of approximating r_g by piecewise linear in t
    err=np.interp(ts,ts[ix],r[ix,1])-r[:,1]
    print(ks,np.round(np.c_[np.sqrt(np.mean(err**2)),np.max(abs(err))],3))
print('response at brightness knots, standardized')
print(np.c_[lv[::10],S[::10]].round(3))
