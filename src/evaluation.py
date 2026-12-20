import torch
from sklearn.metrics import classification_report, confusion_matrix


def collect_predictions(model, dataloader, device):
    model.eval()
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            predictions = torch.argmax(output, dim=1)
            predicted_labels.extend(predictions.cpu().tolist())
            actual_labels.extend(labels.cpu().tolist())

    return actual_labels, predicted_labels


def calculate_confusion_matrix(actual_labels, predicted_labels, class_names):
    labels = range(len(class_names))
    matrix = confusion_matrix(
        y_true=actual_labels,
        y_pred=predicted_labels,
        labels=labels
    )

    return matrix


def generate_classification_report(actual_labels, predicted_labels, class_names):
    labels = range(len(class_names))
    report = classification_report(
        y_true=actual_labels,
        y_pred=predicted_labels,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )

    return report