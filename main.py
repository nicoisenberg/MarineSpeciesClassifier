import argparse
import torch
import torch.nn as nn

from evaluate import evaluate_classifier
from pathlib import Path
from src.dataset import calculate_class_weights, create_dataloader, create_dataset, split_training_dataset
from src.model import MarineClassifier
from src.plotting import plot_training_history
from src.training import train_model


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Classification of marine images."
    )

    parser.add_argument(
        "-a",
        "--augment",
        action="store_true",
        help="Add augmentation to the datasets"
    )

    parser.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs for model training"
    )

    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Output file path"
    )

    parser.add_argument(
        "-p",
        "--patience",
        type=int,
        default=5,
        help="Number of consecutive epochs without improvement in validation loss before stopping training."
    )

    parser.add_argument(
        "-w",
        "--adapt-weights",
        action="store_true",
        help="Adapt weights based on class distribution"
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be greater than zero.")

    if args.patience < 1:
        parser.error("--patience must be greater than zero")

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

    training_source = create_dataset("./data/aqua20/train", args.augment)
    validation_source = create_dataset("./data/aqua20/train")
    test_dataset = create_dataset("./data/aqua20/test")

    if training_source.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and test class mapping do not match.")

    training_dataset, validation_dataset = split_training_dataset(
        training_source,
        validation_source,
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

    if args.adapt_weights:
        class_weights = calculate_class_weights(
            training_dataset=training_dataset,
            num_classes=len(training_source.classes)
        )
        class_weights = class_weights.to(device)
        print(f"Class weights: {class_weights}")
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_function = nn.CrossEntropyLoss()

    model = MarineClassifier().to(device)

    print(f"Model device: {next(model.parameters()).device}")

    optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
    )   

    model, history = train_model(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        loss_function=loss_function,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        output_path=output_path,
        patience=args.patience
    )

    plot_training_history(history, output_path)

    evaluate_classifier(
        model=model,
        dataloader=validation_dataloader,
        class_names=training_source.classes,
        output_path=output_path,
        device=device
    )


if __name__ == "__main__":
    main()