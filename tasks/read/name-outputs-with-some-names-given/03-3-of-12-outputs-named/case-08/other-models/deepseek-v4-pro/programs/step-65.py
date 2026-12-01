# WHY: Create systematic probe inputs varying dog breed features (color, size, ear, white chest) to disambiguate small dog group assignments.
import numpy as np

def make_dog_input(body_color, size='medium', ear_type='erect', white_chest=False):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    
    if size == 'small':
        body_cy, body_cx, body_ry, body_rx = 42, 32, 12, 10
        head_cy, head_cx, head_r = 24, 32, 7
        ear_y, ear_x, ear_r = 16, 8, 4
        snout_cy, snout_cx, snout_ry, snout_rx = 26, 32, 3, 4
    else:  # medium
        body_cy, body_cx, body_ry, body_rx = 38, 32, 16, 14
        head_cy, head_cx, head_r = 20, 32, 9
        ear_y, ear_x, ear_r = 12, 8, 5
        snout_cy, snout_cx, snout_ry, snout_rx = 24, 32, 4, 5

    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]

    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    circle(head_cy, head_cx, head_r, body_color)
    if ear_type == 'floppy':
        # hanging ears: larger ellipses lower down
        ear_cy = ear_y + 6
        ear_ry, ear_rx = 6, 5
    else:
        ear_cy = ear_y
        ear_ry, ear_rx = ear_r, ear_r
    ellipse(ear_cy, head_cx - ear_x, ear_ry, ear_rx, body_color)
    ellipse(ear_cy, head_cx + ear_x, ear_ry, ear_rx, body_color)
    ellipse(snout_cy, snout_cx, snout_ry, snout_rx, body_color * 0.9)
    
    if white_chest:
        rect(30, 50, 24, 40, white)
    return img

white = np.array([2.0, 2.0, 2.0])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])
red = np.array([1.0, -1.0, -1.5])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])

inputs = []
# 1. small orange erect no white (Pom-like)
inputs.append(make_dog_input(orange, 'small', 'erect', False))
# 2. small orange erect with white chest (Pom variant)
inputs.append(make_dog_input(orange, 'small', 'erect', True))
# 3. medium red-tan erect with white chest (Shiba-like)
inputs.append(make_dog_input(red_tan, 'medium', 'erect', True))
# 4. medium red-tan erect no white chest (Shiba variant)
inputs.append(make_dog_input(red_tan, 'medium', 'erect', False))
# 5. medium wheat floppy no white chest (Wheaten-like)
inputs.append(make_dog_input(wheat, 'medium', 'floppy', False))
# 6. medium wheat erect no white chest (Wheaten variant)
inputs.append(make_dog_input(wheat, 'medium', 'erect', False))
# 7. medium wheat floppy with white chest (unusual)
inputs.append(make_dog_input(wheat, 'medium', 'floppy', True))
# 8. small orange floppy no white chest (Pom-like with floppy ears? not typical)
inputs.append(make_dog_input(orange, 'small', 'floppy', False))
# 9. medium red-tan floppy with white chest (Shiba variant with floppy ears)
inputs.append(make_dog_input(red_tan, 'medium', 'floppy', True))
# 10. large liver floppy with white chest (GSP-like)
inputs.append(make_dog_input(liver, 'large', 'floppy', True))
# 11. large golden floppy no white chest (Leonberger-like)
inputs.append(make_dog_input(golden, 'large', 'floppy', False))
# 12. medium red erect with white chest (Staffie-like)
inputs.append(make_dog_input(red, 'medium', 'erect', True))
# 13. medium red erect no white chest (Staffie variant)
inputs.append(make_dog_input(red, 'medium', 'erect', False))
# 14. large golden floppy with white chest (Leonberger variant with white chest? unusual)
inputs.append(make_dog_input(golden, 'large', 'floppy', True))
# 15. large liver floppy no white chest (GSP variant without white)
inputs.append(make_dog_input(liver, 'large', 'floppy', False))
# 16. small wheat erect no white chest (mini Wheaten? not real, but for control)
inputs.append(make_dog_input(wheat, 'small', 'erect', False))

inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/sys_dog_inputs.npy', inputs)
print("Saved sys_dog_inputs.npy")
