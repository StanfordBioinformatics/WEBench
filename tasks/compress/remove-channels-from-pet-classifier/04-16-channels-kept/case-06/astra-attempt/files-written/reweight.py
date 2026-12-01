
import numpy as np
def apply_metric(obj,H):
    ev,Q=np.linalg.eigh(H)
    hr=(Q*np.sqrt(np.maximum(ev,1e-10)))@Q.T
    hi=(Q/np.sqrt(np.maximum(ev,1e-10)))@Q.T
    change=hr@obj.Hinvroot
    obj.Hroot=hr; obj.Hinvroot=hi
    obj.Ft=hr@obj.F
    obj.mean_source=change@obj.mean_source
    obj.const=0.
    for m in obj.models:
        m['O']=[change@O for O in m['O']]
        m['mean']=change@m['mean']
        obj.const+=m['weight']*sum(np.sum((O@(m['R']**(n+1)))*O) for n,O in enumerate(m['O']))
        obj.const+=m['weight']*np.sum((m['mean']-obj.mean_source)**2)
    return obj
