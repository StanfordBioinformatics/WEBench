# WHY: Run source network on the first chunk of calibration original images.
# We'll run all 13 chunks, each of size up to 16.
import os
files = sorted([f for f in os.listdir('/work') if f.startswith('cal_src_')], key=lambda x: int(x.split('_')[-1].split('.')[0]))
print(files)
# We'll execute them one by one.
