
import numpy as np
from seed_fast import draw_fast
GOAL=7047662
TARGET=np.array([11110217, 8318736, 2809923, 6503413, 15644464, 6929123, 2305953, 3329299],dtype=np.uint32)
def search_chunk(arg):
    lo,hi=arg; hits=[]; matches=[]
    for start in range(lo,hi,131072):
        seeds=np.arange(start,min(start+131072,hi),dtype=np.uint32)
        vals=draw_fast(seeds)&np.uint32(0xffffff)
        for seed in seeds[vals==GOAL]:
            seed=int(seed); hits.append(seed)
            r=np.random.RandomState(seed).randint(0,2**32,size=4554+7*256,dtype=np.uint32)
            if np.array_equal(r[4553+np.arange(8)*256]&np.uint32(0xffffff),TARGET):
                matches.append(seed)
    return lo,hi,hits,matches
