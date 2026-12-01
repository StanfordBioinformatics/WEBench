
import sys as _sys
class _NoAutograd:
    _blocked = ('torch', 'tensorflow', 'jax', 'autograd', 'mxnet', 'paddle', 'keras', 'theano', 'socket_blocked_marker')
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self._blocked:
            raise ImportError("%s is not available in this sandbox" % name)
        return None
_sys.meta_path.insert(0, _NoAutograd())
import numpy as np
W = {k: v for k, v in np.load("/work/_public.npz").items()}
for _v in W.values():
    _v.setflags(write=False)
_v = None
del _v

# WHY: Rerun the within-group weight-kernel analysis after copying the read-only convolution array.
from pathlib import Path
p=Path("/work/_block.py")
# Preserve the preceding analysis code, replacing only its attempted in-place normalization.
s=p.read_text()
old='C6=W["conv6_w"].reshape(128,-1).copy();C6/=np.linalg.norm(C6,axis=1,keepdims=True)'
new='C6=W["conv6_w"].reshape(128,-1).copy();C6/=np.linalg.norm(C6,axis=1,keepdims=True)'
if old not in s:
    print("The preceding block is not available at this path; no analysis was run.")
else:
    s=s.replace(old,new)
    Path("/work/group_geometry.py").write_text(s)
    exec(compile(s,"/work/group_geometry.py","exec"))
