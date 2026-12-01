# WHY: Compare saved EXECUTE results and construct geometric stress inputs.
# No network computation or weight fitting occurs.
import numpy as np,json
labels=json.load(open("/work/stress_labels.json"))
all_results={}
for j,label in enumerate(labels):
    r={}
    for pn in [14+2*j,15+2*j]:
        z=np.load(f"/work/pass_{pn}.npz")
        r.update({k:z[k] for k in z.files})
    X=np.load(f"/work/stress_{label}.npy")
    T=r["source__outputs"]
    RT=np.sum((X-r["source__decoded"])**2,axis=1)
    for key in r:
        if not key.endswith("__outputs") or key=="source__outputs": continue
        name=key[:-9]
        Y=r[key]
        K=np.sum(np.expm1(T[:,8:]-Y[:,8:])
                 +(Y[:,:8]-T[:,:8])**2*np.exp(-Y[:,8:])
                 +Y[:,8:]-T[:,8:],axis=1)/16
        RS=np.sum((X-r[name+"__decoded"])**2,axis=1)
        all_results.setdefault(name,[]).append(
            dict(label=label,K=K.tolist(),delta=(RS-RT).tolist(),RT=RT.tolist()))
for name,rows in all_results.items():
    K=np.concatenate([r["K"] for r in rows])
    delta=np.concatenate([r["delta"] for r in rows])
    RT=np.concatenate([r["RT"] for r in rows])
    print(name,"Kmean",round(K.mean(),6),"Kmax",round(K.max(),6),
          "K95",round(np.quantile(K,.95),6),
          "detRec",round(delta.mean()/RT.mean(),6),
          "by variant",[(r["label"],round(np.mean(r["K"]),5)) for r in rows])
json.dump(all_results,open("/work/stress_comparison.json","w"),indent=2)

# Hand-specified geometric paths, not copied from any external images.
def ellipse(cx,cy,rx,ry):
    t=np.linspace(0,2*np.pi,65)
    return np.stack([cx+rx*np.cos(t),cy+ry*np.sin(t)],axis=1)
paths={
0:[ellipse(3.5,3.5,1.85,3.05)],
1:[np.array([(2.3,1.5),(3.7,.3),(3.7,6.7)]),
   np.array([(2.1,6.7),(5.3,6.7)])],
2:[np.array([(1.8,1.4),(2.4,.5),(3.6,.2),(4.9,.6),(5.4,1.5),
             (5.0,2.6),(3.8,3.8),(2.5,5.1),(1.8,6.7),(5.8,6.7)])],
3:[np.array([(1.9,.7),(3.4,.2),(4.9,.5),(5.4,1.5),(4.8,2.5),
             (3.7,3.2),(4.8,3.6),(5.5,4.6),(5.1,5.9),(3.8,6.7),(1.9,6.2)])],
4:[np.array([(4.6,.3),(1.5,4.3),(5.9,4.3)]),
   np.array([(4.6,1.1),(4.6,6.8)])],
5:[np.array([(5.6,.3),(2.1,.3),(1.9,3.2),(3.8,2.8),(5.1,3.4),
             (5.6,4.6),(5.1,5.9),(3.7,6.7),(2.0,6.2)])],
6:[np.array([(5.1,.4),(3.6,.3),(2.4,1.4),(1.9,3.6),(2.0,5.2),
             (2.7,6.5),(4.2,6.7),(5.3,5.8),(5.5,4.6),(4.6,3.5),
             (3.1,3.5),(2.0,4.5)])],
7:[np.array([(1.6,.3),(5.7,.3),(4.5,2.4),(3.4,4.6),(2.8,6.8)]),
   np.array([(2.8,3.4),(5.1,3.4)])],
8:[ellipse(3.5,1.85,1.5,1.55),ellipse(3.5,5.0,1.85,1.7)],
9:[ellipse(3.5,2.0,1.8,1.75),
   np.array([(5.2,1.4),(5.1,3.6),(4.6,5.3),(3.6,6.4),(2.3,6.7)])],
}
# Supersampled distance-to-stroke rasterization.
g=(np.arange(64)+.5)/8-.5
yy,xx=np.meshgrid(g,g,indexing="ij")
points=np.stack([xx,yy],axis=-1)
synth=[]; metadata=[]
for style in range(2):
    for digit in range(10):
        best=np.full((64,64),np.inf)
        for path in paths[digit]:
            p=path.copy()
            p[:,0]+=(.075 if style==0 else -.11)*(p[:,1]-3.5)
            p[:,0]+=(.08 if style==0 else -.12)
            if style==1:
                p[:,1]=3.5+.95*(p[:,1]-3.5)
            for a,b in zip(p[:-1],p[1:]):
                v=b-a
                t=np.clip(np.sum((points-a)*v,axis=-1)/np.dot(v,v),0,1)
                dist=np.sqrt(np.sum((points-a-t[...,None]*v)**2,axis=-1))
                best=np.minimum(best,dist)
        width=.57 if style==0 else .70
        raster=np.clip((width+.10-best)/.20,0,1)
        raster=raster.reshape(8,8,8,8).mean(axis=(1,3))
        image=np.rint(raster*(.95 if style==0 else 1.0)*16)/16
        synth.append(image.ravel());metadata.append({"style":style,"digit":digit})
synth=np.asarray(synth)
np.save("/work/sketch_all.npy",synth)
for i in range(5):
    np.save(f"/work/sketch_{i}.npy",synth[4*i:4*i+4])
json.dump(metadata,open("/work/sketch_metadata.json","w"))
print("Prepared",synth.shape,"sketch inputs; no networks evaluated.")
