# WHY: Whiten the first-layer color basis and deconvolve only that layer,
# keeping the higher-layer weight paths unchanged.
import numpy as np
from scipy.ndimage import gaussian_filter
exec(open("/work/weight_paths.py").read())
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location("wi","/work/weight_inverse.py")
wi=module_from_spec(spec); spec.loader.exec_module(wi)
R,st=spatial_paths(False,0,True)
dc=A["conv1_w"].sum((2,3))
C=st[1].sum((2,3))@dc
G=dc.T@dc
print("first-layer color Gram matrix\n",np.round(G,3))
for ridge in [0,0.01,0.1,1]:
    T=C@np.linalg.inv(G+ridge*np.trace(G)/3*np.eye(3))
    print("\nColor-whitened path, ridge",ridge)
    print(np.round(T,3))
    print("light order",np.argsort(T.mean(1)).tolist())
    print("warm order",np.argsort(T[:,0]-T[:,2]).tolist())
save={}
for ridge in [0.1,1]:
    P=wi.apply_inverse(st[1],wi.inverse_bank(1,ridge))
    save[f"ridge{ridge}"]=P
    Q=gaussian_filter(P,(0,0,5,5))
    regs={
        "all":(slice(8,56),slice(8,56)),
        "forehead":(slice(10,26),slice(24,40)),
        "sides":(slice(18,38),slice(8,22)),
        "muzzle":(slice(28,44),slice(24,40)),
        "chest":(slice(44,58),slice(20,44))
    }
    print("\nSpatial first-layer inverse, ridge",ridge)
    for name,(yy,xx) in regs.items():
        T=Q[:,:,yy,xx].mean((2,3))
        T/=max(np.std(T),1e-12)
        print(name,"RGB\n",np.round(T,2))
np.savez("/work/first_layer_inverse.npz",**save)
