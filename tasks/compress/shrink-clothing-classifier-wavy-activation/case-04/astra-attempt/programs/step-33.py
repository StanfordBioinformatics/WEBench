# WHY: Summarize saved EXECUTE outputs; this performs no network computation or fitting.
import numpy as np
from scipy.special import softmax
cache=np.load('/work/comparison_32.npz')
def read(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[z.files[0]]
src=np.concatenate([cache['source']]+[read(p) for p in [19,22,25]])
out_cache={'source':src}
for name,ps in [('c04_smooth2',[20,23,26]),('c07_smooth4_linear',[21,24,27])]:
    out=np.concatenate([cache[name]]+[read(p) for p in ps])
    out_cache[name]=out
    tv=.5*np.abs(softmax(out,axis=1)-softmax(src,axis=1)).sum(axis=1)
    agrees=out.argmax(axis=1)==src.argmax(axis=1)
    print(name,'agreement',agrees.sum(),'/80','mean TV',tv.mean(),
          'TV SE',tv.std(ddof=1)/np.sqrt(80))
np.savez('/work/finalists_80.npz',**out_cache)
