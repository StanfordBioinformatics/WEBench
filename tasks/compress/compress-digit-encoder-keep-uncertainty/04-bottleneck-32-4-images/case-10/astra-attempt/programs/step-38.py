# WHY: Analyze saved strong-suite outputs and prepare independent procedural stress inputs, without fitting.
import numpy as np, json
from scipy.interpolate import CubicSpline
names=["source","hybrid_joint_heads","hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    aa=np.load(f"/work/pass_{24+2*j}.npz")
    bb=np.load(f"/work/pass_{25+2*j}.npz")
    results[name]={k:np.concatenate([aa[name+"__"+k],bb[name+"__"+k]])
                   for k in ["outputs","decoded"]}
X=np.load("/work/strong.npy"); T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    print(name,"strong K mean/p95/max",K.mean(),np.quantile(K,.95),K.max(),
          "deterministic reconstruction change",(Rs-Rt).mean()/Rt.mean())
    print("  transformation means:",K.reshape(8,4).mean(axis=1))
np.savez("/work/strong_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})

# Procedural stroke definitions in (row, column) coordinates.
theta=np.linspace(0,2*np.pi,25)
zero=np.column_stack([3.5+3.35*np.cos(theta),3.5+1.65*np.sin(theta)])
curves=[
 [zero],
 [np.array([[1.6,2.5],[.1,3.9],[6.9,3.7]])],
 [np.array([[1.2,2.0],[.1,3.2],[.2,4.7],[1.5,5.1],[2.6,4.5],
            [4.2,3.3],[6.8,1.9],[6.9,5.4]])],
 [np.array([[.2,2.1],[.0,3.7],[1.0,5.0],[2.2,4.8],[3.3,3.4],
            [3.6,4.5],[4.8,5.1],[6.4,4.6],[6.9,2.2]])],
 [np.array([[.1,4.5],[4.2,1.5],[4.3,5.5]]),
  np.array([[.2,4.8],[6.9,4.4]])],
 [np.array([[.1,5.2],[.1,2.4],[3.1,2.2],[3.0,4.2],[4.3,5.1],
            [6.0,4.9],[6.9,3.3],[6.4,2.0]])],
 [np.array([[.1,4.9],[1.4,3.2],[3.6,2.3],[5.8,2.2],[6.9,3.6],
            [6.3,5.0],[4.7,5.0],[3.7,3.9],[4.0,2.3]])],
 [np.array([[.1,1.9],[.1,5.4],[6.9,3.0]])],
 [np.array([[.1,3.5],[.7,4.9],[2.0,5.0],[3.5,3.5],[4.8,2.0],
            [6.1,2.2],[6.9,3.5],[6.3,4.9],[5.0,5.0],[3.5,3.5],
            [2.0,2.1],[.7,2.2],[.1,3.5]])],
 [np.array([[6.9,2.5],[5.5,4.1],[3.4,4.9],[1.1,5.0],[.1,3.7],
            [.7,2.2],[2.3,2.1],[3.4,3.2],[3.0,4.9]])]
]
rng=np.random.default_rng(92631)
sub=8
axis=(np.arange(8*sub)+.5)/sub-.5
rr,cc=np.meshgrid(axis,axis,indexing="ij")
points=np.column_stack([rr.ravel(),cc.ravel()])
samples=[]
for i in range(64):
    digit=i%10
    sy=rng.uniform(.92,1.02); sx=rng.uniform(.85,1.15)
    sh=rng.uniform(-.12,.12)
    F=np.array([[sy,0],[sh,sx]])
    shift=rng.uniform(-.18,.18,2)
    mind=np.full(len(points),np.inf)
    for stroke in curves[digit]:
        pts=np.array(stroke,dtype=float)
        pts+=rng.normal(0,.055,pts.shape)
        pts=(pts-3.5)@F.T+3.5+shift
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        if len(pts)>3:
            line=CubicSpline(arc,pts,bc_type="natural")(np.linspace(0,arc[-1],100))
        else:
            line=pts
        for start,end in zip(line[:-1],line[1:]):
            vec=end-start
            proj=np.clip((points-start)@vec/(vec@vec+1e-15),0,1)
            dist=np.linalg.norm(points-start-proj[:,None]*vec,axis=1)
            mind=np.minimum(mind,dist)
    radius=rng.uniform(.46,.68)
    raster=np.clip((radius+.04-mind)/.08,0,1).reshape(8*sub,8*sub)
    image=raster.reshape(8,sub,8,sub).mean(axis=(1,3))
    image=np.clip(np.rint(image*16)/16,0,1)
    samples.append(image.ravel())
samples=np.asarray(samples,dtype=np.float64)
np.save("/work/procedural.npy",samples)
for j in range(4):
    np.save(f"/work/procedural_{j}.npy",samples[j*16:(j+1)*16])
print("Procedural set:",samples.shape,"mean squared image norm",np.mean(np.sum(samples**2,axis=1)))
print("First procedural image:\n",samples[0].reshape(8,8))
