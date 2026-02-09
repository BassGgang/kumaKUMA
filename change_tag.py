import os

# Define the root directory 
root_dir = "/Users/matsunagakenta/Desktop/python/0_kuma/0_train"
bear_dataset_dir = os.path.join(root_dir, "bear.v2i.yolov8")

# Find all label files
label_dirs = [
    os.path.join(bear_dataset_dir, "train/labels"),
    os.path.join(bear_dataset_dir, "valid/labels"),
    os.path.join(bear_dataset_dir, "test/labels"),
]

for label_dir in label_dirs:
    if os.path.exists(label_dir):
        for filename in os.listdir(label_dir):
            if filename.endswith(".txt"):
                filepath = os.path.join(label_dir, filename)
                with open(filepath, "r") as f:
                    lines = f.readlines()

                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if parts and parts[0] == "0":
                        parts[0] = "1"
                        new_lines.append(" ".join(parts) + "\n")
                    else:
                        new_lines.append(line)

                with open(filepath, "w") as f:
                    f.writelines(new_lines)

print("Finished relabeling bear dataset.")