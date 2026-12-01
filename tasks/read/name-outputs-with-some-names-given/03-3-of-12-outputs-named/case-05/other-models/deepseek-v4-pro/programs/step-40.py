# WHY: Use color input logits to distinguish between units within each cluster.
import numpy as np

outputs_color = np.array([
    [1.80644941, 0.13566127, -2.88372397, -2.14327645, -1.50007164, -2.21694589, 1.69118369, -0.54290867, -0.05275935, 0.66457623, -0.77522856, -0.76392937],
    [1.56474948, -0.57180637, -3.20472217, -2.27381992, 0.24344966, -2.52543116, 0.77002621, -0.99514353, -0.47155848, -0.73475444, -3.17981482, 1.19892514],
    [1.50564313, -0.96850675, -4.38101053, -5.16367292, 0.60947692, -2.80208421, 1.89586341, -0.29861894, -0.45398852, 0.88704789, 0.62576288, -0.30282477],
    [1.60487032, -1.47997367, -5.56970453, -5.31798077, 2.35854101, -3.63113785, 0.75295871, -1.10543406, -1.27971661, -0.52650225, -2.73333549, 2.24083090],
    [2.26281738, 0.19677269, -7.87518835, -7.24036455, -0.66196066, -4.22952366, 3.27825332, -1.87927306, -1.84755123, 3.73899889, 2.37731004, -1.85494757],
    [-0.47535151, -1.28304756, 1.61320317, 2.43419075, -3.25605774, -3.03615236, -2.10162044, 0.26566038, 0.59073848, -1.00385070, -4.28470182, -0.40105298],
    [0.70258284, -1.71658814, -5.77209425, -5.93256140, 3.54744983, -3.44487762, -0.23972096, -0.94481128, -1.69324493, -1.19883144, -2.71138549, 3.13657117],
    [0.65051115, -2.45847774, -10.11893368, -13.18944550, 4.30504370, -4.16045952, 0.19889714, -1.85104740, -3.02881813, 2.02183843, 3.72832656, 2.72270465],
    [1.98051476, 0.29200158, -3.34775066, -2.64921999, -2.04559827, -2.57811689, 2.08749366, -0.33481735, 0.20378816, 0.41383862, -0.80583811, -0.96104264]
])

color_names = ['white', 'black', 'red', 'green', 'blue', 'gray', 'cyan', 'magenta', 'yellow']

print("Mean logits across 9 color inputs:")
for u in range(12):
    mean_logit = np.mean(outputs_color[:, u])
    print(f" Unit {u}: mean {mean_logit:.4f}")

# For each unit, find which color gives highest logit
print("\nColor with highest logit per unit:")
for u in range(12):
    best_color_idx = np.argmax(outputs_color[:, u])
    best_color = color_names[best_color_idx]
    best_logit = outputs_color[best_color_idx, u]
    print(f" Unit {u}: {best_color} ({best_logit:.4f})")

# Look at the cat cluster [0,6,9] and their color profiles
print("\nCat cluster [0,6,9] color logits:")
for u in [0,6,9]:
    print(f" Unit {u}: {dict(zip(color_names, outputs_color[:, u].round(3)))}")

# Group D cluster [11,4,10] color logits:
print("\nGroup D cluster [11,4,10] color logits:")
for u in [11,4,10]:
    print(f" Unit {u}: {dict(zip(color_names, outputs_color[:, u].round(3)))}")

# Group C cluster [2,3,5] color logits:
print("\nGroup C cluster [2,3,5] color logits:")
for u in [2,3,5]:
    print(f" Unit {u}: {dict(zip(color_names, outputs_color[:, u].round(3)))}")
