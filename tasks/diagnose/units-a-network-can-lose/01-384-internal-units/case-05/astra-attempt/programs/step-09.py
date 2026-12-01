# WHY: Exclude additional silent-set candidates using further full activation-region bounds and exact affine comparisons.
import sys, numpy as np
sys.path.insert(0,"/work")
from region_analysis import *
st=np.load("/work/region_state.npz")
pairs=st["pairs"]; ss=st["ss"]; regions=list(st["regions"])
logs=[]
for seed in range(5,25):
    signs,M,P,A,b=region(1000+seed)
    LB,UB=row_bounds(P,A,b)
    cross=np.flatnonzero((LB < -1e-5)&(UB>1e-5))
    anchors=[j for j in [93,180,0,1,2,3,4] if j in cross]
    anchors += [int(j) for j in cross if j not in anchors][:8]
    before=len(pairs)
    pairs=ff_filter(pairs,M,P,anchors)
    ss=ss_filter(ss,P,UB)
    regions.append(signs)
    print("region",seed,"crossings",len(cross),"first sets",before,"->",len(pairs),"second sets",int(ss.sum()))
np.savez("/work/region_state.npz",pairs=pairs,ss=ss,regions=np.array(regions))
print("remaining first sets",pairs.tolist())
print("remaining second sets",np.argwhere(ss).tolist())
