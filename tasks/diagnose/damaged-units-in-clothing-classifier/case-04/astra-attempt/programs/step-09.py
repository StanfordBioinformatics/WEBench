# WHY: Match initialization fingerprints while allowing earlier RNG consumption, using weights only.
import numpy as np,time
z=np.load("/work/source_weights.npz"); A=z["W1"]
obs_near=A[:,1:3]-A[:,0,None]
obs_far=A[:,[27,756,783]]-A[:,0,None]
seeds=list(range(512))+[777,1000,1234,1337,1729,2023,2024,2025,2026,3141,4096,4321,5678,9999,10000,12345,54321,314159,271828,123456,1234567,20240101,20250101,20250201,20250301,20250401,20250501,20250601,20250701,20250801,20250901,20251001,20251101,20251201]
hits=[]; start=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=110000,dtype=np.uint32)
    u=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    n=len(u)-784
    d=u[1:n+1]-u[:n]
    f=u[27:n+27]-u[:n]
    for j in range(12):
        ix=np.flatnonzero(np.abs(d-obs_near[j,0])<1e-5)
        ix=ix[np.abs(u[ix+2]-u[ix]-obs_near[j,1])<1e-5]
        for k in ix:
            e=np.max(np.abs(u[k+np.array([27,756,783])]-u[k]-obs_far[j]))
            if e<1e-4:
                hit=(seed,j,int(k),float(e),"near")
                print("MATCH",hit,flush=True);hits.append(hit)
        ix=np.flatnonzero(np.abs(f-obs_far[j,0])<1e-5)
        ix=ix[np.abs(u[ix+756]-u[ix]-obs_far[j,1])<1e-5]
        ix=ix[np.abs(u[ix+783]-u[ix]-obs_far[j,2])<1e-5]
        for k in ix:
            hit=(seed,j,int(k),float(np.max(np.abs(u[k+np.array([27,756,783])]-u[k]-obs_far[j]))),"corners")
            print("MATCH",hit,flush=True);hits.append(hit)
print("elapsed",time.time()-start,"hits",hits)
import json
open("/work/offset_seed_hits.json","w").write(json.dumps(hits))
