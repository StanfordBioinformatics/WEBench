# WHY: Create test inputs to verify within-group assignments: white chest vs no white chest for group 4.
import numpy as np

def draw_dog_with_white_chest(white_chest=True, body_color=None, small=False):
    if body_color is None:
        body_color = np.array([0.8, -0.4, -1.2])  # red_tan
    white = np.array([2.0, 2.0, 2.0])
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    # body ellipse
    if small:
        cy, cx, ry, rx = 42, 32, 12, 10
        hy, hx, hr = 24, 32, 7
        ear_y, ear_x, ear_r = 16, 8, 4
    else:
        cy, cx, ry, rx = 38, 32, 18, 14
        hy, hx, hr = 20, 32, 9
        ear_y, ear_x, ear_r = 12, 8, 5
    body = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
    head = ((yy-hy)**2 + (xx-hx)**2) < hr**2
    ear_left = ((yy - (hy - ear_y))**2 + (xx - (hx - ear_x))**2) < ear_r**2
    ear_right = ((yy - (hy - ear_y))**2 + (xx - (hx + ear_x))**2) < ear_r**2
    for ch in range(3):
        img[ch, body] = body_color[ch]
        img[ch, head] = body_color[ch]
        img[ch, ear_left] = body_color[ch]
        img[ch, ear_right] = body_color[ch]
    if white_chest:
        chest = (yy >= 30) & (yy < 50) & (xx >= 22) & (xx < 42)
        for ch in range(3):
            img[ch, chest] = white[ch]
    return img

inputs = []
# Input 0: white chest, red_tan, medium (like Shiba)
inputs.append(draw_dog_with_white_chest(True, np.array([0.8, -0.4, -1.2]), small=False))
# Input 1: no white chest, red_tan, medium (like Shiba without white? Actually Shiba always has white, but we want to see effect)
inputs.append(draw_dog_with_white_chest(False, np.array([0.8, -0.4, -1.2]), small=False))
# Input 2: white chest, wheat, medium
inputs.append(draw_dog_with_white_chest(True, np.array([0.9, 0.3, -0.4]), small=False))
# Input 3: no white chest, wheat, medium (Wheaten-like)
inputs.append(draw_dog_with_white_chest(False, np.array([0.9, 0.3, -0.4]), small=False))
# Input 4: no white chest, orange, small (Pom-like)
inputs.append(draw_dog_with_white_chest(False, np.array([1.0, -0.5, -1.5]), small=True))

inputs = np.stack(inputs, axis=0).reshape(5, -1)
np.save('/work/test_white_chest.npy', inputs)
print("Saved test_white_chest inputs")
