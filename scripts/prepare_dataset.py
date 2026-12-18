from datasets import load_dataset
from collections import Counter
from pathlib import Path

def is_target_class(sample, target_indices):
    return sample["label"] in target_indices

def export_dataset(dataset, output_path):
    for index, sample in enumerate(dataset):
        image = sample["image"].convert("RGB")
        label = sample["label"]
        class_name = dataset.features["label"].int2str(label)
        class_directory = output_path / class_name
        class_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        updated_output_path = class_directory / f"image_{index:03d}.jpg"
        image.save(updated_output_path)


dataset = load_dataset("taufiktrf/AQUA20")

target_classes = ["rayfish", "shark", "turtle"]
target_indices = []

for target_class in target_classes:
    index = dataset["train"].features["label"].str2int(target_class)
    target_indices.append(index)

for split in ["train", "test"]:
    print(f"\nOriginal {split} dataset:")
    current_dataset = dataset[split]
    counts = Counter(current_dataset["label"])

    for target_class in target_classes:
        index = current_dataset.features["label"].str2int(target_class)
        print(f"{target_class}: {counts[index]}")
        

filtered_training_dataset = dataset["train"].filter(
    is_target_class,
    fn_kwargs={"target_indices": target_indices}
)
filtered_test_dataset = dataset["test"].filter(
    is_target_class,
    fn_kwargs={"target_indices": target_indices}
)

datasets = {
    "train": filtered_training_dataset,
    "test": filtered_test_dataset
}

for split in ["train", "test"]:
    output_path = Path("data") / "aqua20" / split
        
    export_dataset(
        dataset=datasets[split],
        output_path=output_path
    )

    print(f"Exported {split} dataset:")

    for target_class in target_classes:
        images_directory = output_path / target_class
        images_count = len(list(images_directory.glob("*.jpg")))
        print(f"{target_class}: {images_count}")

