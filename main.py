import argparse
import torch
import torch.nn as nn

from evaluate import evaluate_classifier
from pathlib import Path
from src.dataset import calculate_class_weights, create_dataloader, create_dataset, split_training_dataset
from src.model import MarineClassifier
from src.model_io import save_model
from src.plotting import plot_training_history
from src.training import train_model


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Classification of marine images."
    )

    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Output file path"
    )

    args = parser.parse_args()

    return args


def main():

    args = parse_arguments()
    
    output_path = Path(args.output)
    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Selected device: {device}")

    dataset = create_dataset("./data/aqua20/train")
    test_dataset = create_dataset("./data/aqua20/test")

    if dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and test class mapping do not match.")

    training_dataset, validation_dataset = split_training_dataset(
        dataset,
        validation_percentage=0.2
    )

    print(f"Number of training images: {len(training_dataset)}")
    print(f"Number of validation images: {len(validation_dataset)}")
    print(f"Number of test images: {len(test_dataset)}")

    training_dataloader = create_dataloader(
        training_dataset,
        batch_size=16,
        shuffle=True
    )
    validation_dataloader = create_dataloader(
        validation_dataset,
        batch_size=16,
        shuffle=False
    )
    test_dataloader = create_dataloader(
        test_dataset,
        batch_size=16,
        shuffle=False
    )

    print(f"Batches of the training dataloader: {len(training_dataloader)}")
    print(f"Batches of the validation dataloader: {len(validation_dataloader)}")
    print(f"Batches of the test dataloader: {len(test_dataloader)}")

    class_weights = calculate_class_weights(
        training_dataset=training_dataset,
        num_classes=len(dataset.classes)
    )
    class_weights = class_weights.to(device)
    print(f"Updates weights: {class_weights}")

    model = MarineClassifier().to(device)

    print(f"Model device: {next(model.parameters()).device}")

    optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
    )   

    loss_function = nn.CrossEntropyLoss(weight=class_weights)

    model, history = train_model(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        loss_function=loss_function,
        optimizer=optimizer,
        epochs=20,
        device=device
    )

    plot_training_history(history, output_path)

    save_model(
        model=model,
        output_path=output_path
    )

    evaluate_classifier(
        model=model,
        dataloader=validation_dataloader,
        class_names=dataset.classes,
        output_path=output_path,
        device=device
    )


if __name__ == "__main__":
    main()