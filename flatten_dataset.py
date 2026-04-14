import shutil
from pathlib import Path

base = Path('Student-engagement-dataset')

# Move files from Engaged/* to top-level
engaged_dir = base / 'Engaged'
if engaged_dir.exists():
    for subdir in engaged_dir.iterdir():
        if subdir.is_dir():
            for file in subdir.iterdir():
                if file.is_file():
                    dest = base / subdir.name / file.name
                    dest.parent.mkdir(exist_ok=True)
                    shutil.move(str(file), str(dest))
                    print(f"Moved {file.name} to {subdir.name}/")
    shutil.rmtree(engaged_dir)
    print("Removed Engaged folder")

# Move files from Not engaged/* to top-level
not_engaged_dir = base / 'Not engaged'
if not_engaged_dir.exists():
    for subdir in not_engaged_dir.iterdir():
        if subdir.is_dir():
            for file in subdir.iterdir():
                if file.is_file():
                    dest = base / subdir.name / file.name
                    dest.parent.mkdir(exist_ok=True)
                    shutil.move(str(file), str(dest))
                    print(f"Moved {file.name} to {subdir.name}/")
    shutil.rmtree(not_engaged_dir)
    print("Removed 'Not engaged' folder")

print("\nDataset structure after flattening:")
for dir in sorted(base.iterdir()):
    if dir.is_dir():
        count = len(list(dir.glob('*')))
        print(f"  {dir.name}: {count} files")
