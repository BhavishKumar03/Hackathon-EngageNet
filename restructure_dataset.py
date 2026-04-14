import os
import shutil

base_dir = r"d:/Hackathon/Student-engagement-dataset"

# Source paths
engaged_dir = os.path.join(base_dir, "Engaged")
not_engaged_dir = os.path.join(base_dir, "Not engaged")

# Target directories
classes = ["confused", "engaged", "frustrated", "bored", "drowsy", "Looking Away"]
for cls in classes:
    os.makedirs(os.path.join(base_dir, cls), exist_ok=True)

# Move files
def move_files(src_dir, target_cls):
    if os.path.exists(src_dir):
        for file in os.listdir(src_dir):
            if file.endswith(('.jpg', '.png', '.jpeg')):
                shutil.move(os.path.join(src_dir, file), os.path.join(base_dir, target_cls, file))

# From Engaged
move_files(os.path.join(engaged_dir, "confused"), "confused")
move_files(os.path.join(engaged_dir, "engaged"), "engaged")
move_files(os.path.join(engaged_dir, "frustrated"), "frustrated")

# From Not engaged
move_files(os.path.join(not_engaged_dir, "bored"), "bored")
move_files(os.path.join(not_engaged_dir, "drowsy"), "drowsy")
move_files(os.path.join(not_engaged_dir, "Looking Away"), "Looking Away")

print("Dataset restructured successfully!")