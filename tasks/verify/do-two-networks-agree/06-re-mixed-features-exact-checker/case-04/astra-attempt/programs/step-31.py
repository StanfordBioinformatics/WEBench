# WHY: Generate LP extrema of convex gate regions from weights alone, without evaluating or fitting network behavior.
import pickle,numpy as np
from scipy.optimize import linprog
d=pickle.load(open('/work/symbolic.pkl','rb'))
p=pickle.load(open('/work/pairings.pkl','rb'))
E1=np.array(d['history'][0]['definitions'],float)
E2=np.array(d['history'][1]['definitions'],float)
n=len(E1)
basic_A=np.concatenate([E1[:,1:],-np.eye(n)],axis=1)
basic_b=-E1[:,0]
capsA=[a for a,b in p[2]]
capsB=[b for a,b in p[2]]
# Both domains are convex: all differing B gates active, or their mean preactivation nonnegative.
domain_constraints=[
    (-E2[capsB,1:],E2[capsB,0]),
    (-np.mean(E2[capsA,1:],axis=0,keepdims=True),np.array([np.mean(E2[capsA,0])]))
]
directions=[]
for row in np.eye(16):
    directions.extend([row,-row])
for row in E1[:16,1:]:
    directions.extend([row,-row])
points=[];records=[]
for j,v in enumerate(directions):
    for domain,(G,g) in enumerate(domain_constraints):
        c=np.zeros(16+n);c[:16]=-v
        res=linprog(c,A_ub=np.vstack([basic_A,G]),b_ub=np.concatenate([basic_b,g]),
                    bounds=[(-1,1)]*16+[(0,None)]*n,method='highs')
        assert res.success,res.message
        points.append(res.x[:16].copy())
        records.append((j,domain,float(-res.fun)))
points=np.array(points)
np.save('/work/extreme_candidates.npy',points)
pickle.dump(records,open('/work/extreme_records.pkl','wb'))
for j in range(0,len(points),8):
    np.save('/work/extreme_batch_%02d.npy'%(j//8),points[j:j+8])
print('generated',len(points),'LP extreme points in',len(points)//8,'batches')
print('coordinate range',points.min(),points.max())
