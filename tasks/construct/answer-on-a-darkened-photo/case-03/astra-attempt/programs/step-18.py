# WHY: Enforce the scale-homogeneity of the max-pooling proxy using weight-derived variances.
from pathlib import Path
import shutil
shutil.copyfile("/work/answer.npz","/work/composed_fixed_pool_design.npz")
p=Path("/work/construct.py"); s=p.read_text()
s=s.replace(
'beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+beta_nat-CENT["beta3"]',
'''pool_ratio=np.sqrt(np.maximum(np.diag(gs),1e-12)/np.maximum(np.diag(gnat),1e-12))
    beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+(beta_nat-CENT["beta3"])*pool_ratio''')
p.write_text(s)
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
construct.third_spatial_decoder()
construct.late_statistics()
construct.bottleneck_and_head()
construct.dense_head_geometry()
construct.write_answer()
