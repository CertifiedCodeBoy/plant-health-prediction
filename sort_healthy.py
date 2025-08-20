import os
import shutil

# Paths
src = "D:/dwlds/archive/PlantVillage"   # original dataset path
dst = "./dataset"        # new dataset path

# Create folders
os.makedirs(os.path.join(dst, "healthy"), exist_ok=True)
os.makedirs(os.path.join(dst, "unhealthy"), exist_ok=True)

# Loop over all class folders
for folder in os.listdir(src):
    folder_path = os.path.join(src, folder)
    if not os.path.isdir(folder_path):
        continue
    
    # Check if it's a "healthy" class
    if "healthy" in folder.lower():
        target = os.path.join(dst, "healthy")
    else:
        target = os.path.join(dst, "unhealthy")
    
    # Copy images
    for file in os.listdir(folder_path):
        if file.endswith((".jpg", ".png", ".jpeg")):
            shutil.copy(os.path.join(folder_path, file), target)

print("✅ Dataset trimmed into 2 classes: healthy & unhealthy")
