import torch
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms


def create_dataset(path, augment=False):
    if augment:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor()
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    dataset = datasets.ImageFolder(
        path,
        transform=transform
    )

    return dataset


def create_dataloader(dataset, batch_size, shuffle):
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader


def split_dataset(dataset, training_percentage, validation_percentage):
    if training_percentage + validation_percentage >= 1:
        raise ValueError("Training and validation percentages must sum to less than 1.")

    training_size = int(len(dataset) * training_percentage)
    validation_size = int(len(dataset) * validation_percentage)
    test_size = len(dataset) - training_size - validation_size

    if training_size < 1 or validation_size < 1 or test_size < 1:
        raise ValueError("Each dataset split must contain at least one image.")

    generator = torch.Generator()
    generator.manual_seed(42)

    training_dataset, validation_dataset, test_dataset = random_split(
        dataset,
        [training_size, validation_size, test_size],
        generator=generator
    )

    return training_dataset, validation_dataset, test_dataset


def split_training_dataset(training_source, validation_source, validation_percentage):
    if training_source.samples != validation_source.samples:
        raise ValueError("Training and validation sources must contain identical samples in the same order.")
    
    indices = list(range(len(training_source)))
    labels = training_source.targets
    training_indices, validation_indices = train_test_split(
        indices,
        test_size=validation_percentage,
        stratify=labels,
        random_state=42
    )

    training_dataset = Subset(training_source, training_indices)
    validation_dataset = Subset(validation_source, validation_indices)

    return training_dataset, validation_dataset


def calculate_class_weights(training_dataset, num_classes):
    labels = []
    for index in training_dataset.indices:
        labels.append(training_dataset.dataset.targets[index])

    class_counts = Counter(labels)
    updated_weights = []
    total_images = len(training_dataset)
    
    for class_index in range(num_classes):
        if class_counts[class_index] > 0:
            weight = total_images / (num_classes * class_counts[class_index])
            updated_weights.append(weight)
        else:
            raise ValueError(f"Class count of class {class_index} is 0") 

    updated_weights = torch.tensor(updated_weights, dtype=torch.float32)
    
    return updated_weights

