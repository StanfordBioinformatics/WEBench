
import sys
sys.path.insert(0,'/work')
import importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import numpy as np
rngE = np.random.default_rng(911)
E = m.make_photos(16, rngE)
ye, ue, be = m.camera(E, np.random.default_rng(912), noise=True)
np.save('/work/eval2_photo16.npy', ((E-0.5)/0.25).reshape(16,-1))
np.save('/work/eval2_cam16.npy', ((ye-0.5)/0.25).reshape(16,-1))
print('fresh eval set saved', E.shape)
