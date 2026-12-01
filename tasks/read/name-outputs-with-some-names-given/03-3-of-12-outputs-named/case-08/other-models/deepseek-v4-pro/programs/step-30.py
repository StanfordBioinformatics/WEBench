# WHY: Analyze pass_1 outputs to classify units into cats and dogs using known units as seeds.
import numpy as np

data = np.load('/work/pass_1.npz')
outputs = data['source__outputs']  # 16x12

# Known units: 0,3 are cats; 5 is dog.
cat_units = [0, 3]
dog_units = [5]

# Compute the mean output pattern for cats and dogs across the 16 inputs
cat_mean = outputs[:, cat_units].mean(axis=1)  # 16
dog_mean = outputs[:, dog_units].mean(axis=1)  # 16

# For each unit, compute correlation with cat_mean and dog_mean
for u in range(12):
    corr_cat = np.corrcoef(outputs[:, u], cat_mean)[0,1]
    corr_dog = np.corrcoef(outputs[:, u], dog_mean)[0,1]
    print(f"Unit {u}: corr_cat={corr_cat:.4f}, corr_dog={corr_dog:.4f}, diff={corr_cat - corr_dog:.4f}")
