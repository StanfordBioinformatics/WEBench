# WHY: Create simple color inputs to probe breed preferences.
import numpy as np

def make_color_input(r, g, b):
    # r,g,b in standardized space
    img = np.zeros((3,64,64), dtype=np.float32)
    img[0] = r
    img[1] = g
    img[2] = b
    return img.flatten()

colors = {
    "white": (2.0, 2.0, 2.0),
    "black": (-2.0, -2.0, -2.0),
    "red": (2.0, -2.0, -2.0),
    "green": (-2.0, 2.0, -2.0),
    "blue": (-2.0, -2.0, 2.0),
    "gray": (0.0, 0.0, 0.0),
    "cyan": (-2.0, 2.0, 2.0),
    "magenta": (2.0, -2.0, 2.0),
    "yellow": (2.0, 2.0, -2.0),
}

inputs = []
names = []
for name, (r,g,b) in colors.items():
    inputs.append(make_color_input(r,g,b))
    names.append(name)

inputs = np.array(inputs, dtype=np.float64)
np.save('/work/color_inputs.npy', inputs)
print("Saved color inputs:", names)
