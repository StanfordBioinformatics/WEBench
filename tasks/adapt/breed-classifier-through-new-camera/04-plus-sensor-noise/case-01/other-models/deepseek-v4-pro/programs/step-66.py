# WHY: Compute the logit mean difference between source on original and source on camera for the calibration set.
# We'll run source on original chunks first.
import os

# List files
src_files = sorted([f for f in os.listdir('/work') if f.startswith('cal_src_')], key=lambda x: int(x.split('_')[-1].split('.')[0]))
cam_files = sorted([f for f in os.listdir('/work') if f.startswith('cal_cam_')], key=lambda x: int(x.split('_')[-1].split('.')[0]))
print("SRC files:", src_files)
print("CAM files:", cam_files)

# We'll run source on all src files. First, let's run on the first one to test.
# We can batch them? EXECUTE only runs one pass per call. We'll need 13 passes for src, 13 for cam.
# Let's start with src_0.
