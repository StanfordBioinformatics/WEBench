# WHY: Look for a matching initialization seed using weight correlations, without constructing or running a network.
import numpy as np, importlib.util, time
z=np.load("/work/weights.npz")
print("torch available",importlib.util.find_spec("torch") is not None)
if importlib.util.find_spec("torch") is not None:
    import torch
    torch.set_num_threads(2)
    shapes=[("W1",(320,96),96),("b1",(320,),96),
            ("W2",(16,320),320),("b2",(16,),320),
            ("W3",(320,16),16),("b3",(320,),16),
            ("W4",(40,320),320),("b4",(40,),320)]
    seeds=list(range(256))+[314,512,777,999,1000,1024,1234,1337,1729,2020,2021,2022,2023,2024,2025,2026,2048,4096,10000,12345,54321,65536,8675309]
    matches=[]
    best=(-1,None)
    for seed in seeds:
        gen=torch.Generator().manual_seed(seed)
        init={}
        for name,shape,fan in shapes:
            init[name]=torch.empty(shape,dtype=torch.float32).uniform_(-1/np.sqrt(fan),1/np.sqrt(fan),generator=gen).numpy().astype(float)
        score=np.corrcoef(init["W3"].ravel(),z["W3"].ravel())[0,1]
        matches.append((score,seed))
        if score>best[0]:
            best=(score,seed)
            np.savez("/work/init_best.npz",**init,seed=np.array(seed))
    print("top seed comparisons",sorted(matches,reverse=True)[:15])
    iz=np.load("/work/init_best.npz")
    for name,shape,fan in shapes:
        if name=="W2":
            idx=np.flatnonzero(np.linalg.norm(z[name],axis=1)>0)
            x=iz[name][idx]; y=z[name][idx]
        else: x=iz[name]; y=z[name]
        print(name,"corr",np.corrcoef(x.ravel(),y.ravel())[0,1],"exact matches",np.sum(x==y),"of",x.size)
else:
    print("No seed search performed.")
