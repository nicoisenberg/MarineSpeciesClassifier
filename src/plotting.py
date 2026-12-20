import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay   


def plot_training_history(history, output_path):
    epochs = range(1, len(history["training_loss"]) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["training_loss"],
        marker="o",
        color="red",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["validation_loss"],
        marker="o",
        color="blue",
        label="Validation Loss"
    )

    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(output_path / "losses_plot.png")

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["training_accuracy"],
        marker="o",
        color="red",
        label="Training Accuracy"
    )
    
    plt.plot(
        epochs,
        history["validation_accuracy"],
        marker="o",
        color="blue",
        label="Validation Accuracy"
    )

    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(output_path / "accuracies_plot.png")

    plt.close()


def plot_confusion_matrix(matrix, class_names, output_path):
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path / "confusion_matrix.png")
    plt.close()