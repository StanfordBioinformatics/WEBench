import numpy as np
base=[24, 25, 26, 27, 28, 80, 81, 137, 138, 139, 194, 195, 196, 197, 307, 308, 364, 365, 366, 421, 422, 423, 424, 477, 534, 535, 591, 592, 593]
ops=[648, 649, 650, 651, 704, 761, 762, 818, 819, 820, 931, 988, 989, 1045, 1046, 1047, 1158, 1215, 1216, 1272, 1273, 1274, 1385, 1442, 1443, 1612, 1669, 1670, 1839, 1896, 1897, 2066, 2293, 2520]
n=2520
def vector_draw(seeds):
    saved={}; s=seeds
    bs=set(base)
    if 0 in bs:saved[0]=s
    for k in range(1,max(base)+1):
        s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(k)
        if k in bs:saved[k]=s
    for k in ops:
        y=(saved[k-624]&np.uint32(0x80000000))|(saved[k-623]&np.uint32(0x7fffffff))
        saved[k]=saved[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=saved[n]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    y=y^(y>>np.uint32(18))
    return y
