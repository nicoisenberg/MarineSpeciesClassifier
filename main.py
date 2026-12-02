import torch
import torch.nn as nn

from pathlib import Path
from src.dataset import create_dataloader, create_dataset, split_dataset
from src.model import MarineClassifier
from src.model_io import save_model, load_model
from src.plotting import plot_training_history
from src.training import train_model, evaluate_model


def main():

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Selected device: {device}")

    dataset = create_dataset("./data")

    print(f"Class names: {dataset.classes}")
    print(f"Class indexes: {dataset.class_to_idx}")
    print(f"Number of images: {len(dataset)}")

    training_dataset, validation_dataset, test_dataset = split_dataset(
        dataset,
        training_percentage=0.5,
        validation_percentage=0.25
    )

    print(f"Number of training images: {len(training_dataset)}")
    print(f"Number of validation images: {len(validation_dataset)}")
    print(f"Number of test images: {len(test_dataset)}")
    print(f"Training images indices: {training_dataset.indices}")
    print(f"Validation images indices: {validation_dataset.indices}")
    print(f"Test images indices: {test_dataset.indices}")

    training_dataloader = create_dataloader(
        training_dataset,
        batch_size=2,
        shuffle=True
    )
    validation_dataloader = create_dataloader(
        validation_dataset,
        batch_size=2,
        shuffle=False
    )
    test_dataloader = create_dataloader(
        test_dataset,
        batch_size=2,
        shuffle=False
    )

    print(f"Batches of the training dataloader: {len(training_dataloader)}")
    print(f"Batches of the validation dataloader: {len(validation_dataloader)}")
    print(f"Batches of the test dataloader: {len(test_dataloader)}")

    model = MarineClassifier().to(device)

    print(f"Model device: {next(model.parameters()).device}")

    optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
    )   

    loss_function = nn.CrossEntropyLoss()

    model, history = train_model(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        loss_function=loss_function,
        optimizer=optimizer,
        epochs=20,
        device=device
    )

    output_path = Path("output")
    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_training_history(history, output_path)

    test_loss, test_accuracy = evaluate_model(
        model=model,
        dataloader=test_dataloader,
        loss_function=loss_function,
        device=device
    )

    print(
        f"Test Loss: {test_loss:.4f} | "
        f"Test Accuracy: {test_accuracy:.2%}"
    )

    save_model(
        model=model,
        output_path=output_path
    )

    loaded_model = MarineClassifier().to(device)
    loaded_model = load_model(
        model=loaded_model,
        model_path=output_path / "model.pth",
        device=device
    )

    loaded_model_test_loss, loaded_model_test_accuracy = evaluate_model(
        model=loaded_model,
        dataloader=test_dataloader,
        loss_function=loss_function,
        device=device
    )

    print(
        f"Test Loss Loaded Model: {loaded_model_test_loss:.4f} | "
        f"Test Accuracy Loaded Model: {loaded_model_test_accuracy:.2%}"
    )


if __name__ == "__main__":
    main()