import torch

from pathlib import Path
from src.dataset import create_dataloader, create_dataset, split_training_dataset
from src.evaluation import collect_predictions, calculate_confusion_matrix, generate_classification_report
from src.model import MarineClassifier
from src.model_io import load_model
from src.plotting import plot_confusion_matrix


def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Selected device: {device}")

    dataset = create_dataset("./data/aqua20/train")

    _, validation_dataset = split_training_dataset(
        dataset,
        dataset,
        validation_percentage=0.2
    )

    print(f"Number of validation images: {len(validation_dataset)}")

    validation_dataloader = create_dataloader(
        validation_dataset,
        batch_size=16,
        shuffle=False
    )

    print(f"Batches of the validation dataloader: {len(validation_dataloader)}")

    output_path = Path("output")
    model = MarineClassifier().to(device)
    print(f"Model device: {next(model.parameters()).device}")
    model_path = output_path / "model.pth"
    model = load_model(
        model=model,
        model_path=model_path,
        device=device
    )

    class_names = dataset.classes
    
    evaluate_classifier(
        model=model,
        dataloader = validation_dataloader,
        class_names=class_names,
        output_path=output_path,
        device=device        
    )


def evaluate_classifier(model, dataloader, class_names, output_path, device):
    actual_labels, predicted_labels = collect_predictions(
        model=model,
        dataloader=dataloader,
        device=device
    )

    confusion_matrix = calculate_confusion_matrix(
        actual_labels=actual_labels,
        predicted_labels=predicted_labels,
        class_names=class_names
    )

    plot_confusion_matrix(
        matrix=confusion_matrix,
        class_names=class_names,
        output_path=output_path
    )

    classification_report = generate_classification_report(
        actual_labels=actual_labels,
        predicted_labels=predicted_labels,
        class_names=class_names
    )

    print(classification_report)


if __name__ == "__main__":
    main()
