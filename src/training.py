import torch
from src.model_io import save_model, load_model


def train_model(model, training_dataloader, validation_dataloader, loss_function, optimizer, epochs, device, output_path, patience):
    history = {
        "training_loss": [],
        "validation_loss": [],
        "training_accuracy": [],
        "validation_accuracy": []
    }

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    
    for epoch in range(epochs):
        model.train()
        loss_sum = 0
        epoch_weight = 0
        samples = 0
        true_predictions = 0
        
        for images, labels in training_dataloader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = loss_function(output, labels)
            
            if loss_function.weight is None:
                batch_weight = len(labels)
            else:
                batch_weights = loss_function.weight[labels]
                batch_weight = batch_weights.sum().item()
            
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * batch_weight
            epoch_weight += batch_weight
            samples += len(labels)
            predictions = torch.argmax(output, dim=1)
            true_predictions += (predictions == labels).sum().item()

        validation_loss, validation_accuracy = evaluate_model(
            model=model,
            dataloader=validation_dataloader,
            loss_function=loss_function,
            device=device
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            save_model(
                model=model,
                output_path=output_path
            )
            epochs_without_improvement = 0 
        else:
            epochs_without_improvement += 1

        training_loss = loss_sum / epoch_weight
        training_accuracy = true_predictions / samples

        history["training_loss"].append(training_loss)
        history["training_accuracy"].append(training_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Epoch: {epoch + 1} | "
            f"Train loss: {training_loss:.4f} | "
            f"Val loss: {validation_loss:.4f} | "
            f"Train acc: {training_accuracy:.2%} | "
            f"Val acc: {validation_accuracy:.2%}"
        )

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"No improvement in validation loss for "
                f"{epochs_without_improvement} consecutive epochs."
            )
            break
        
    print(
        f"Best epoch: {best_epoch + 1}\n"
        f"Best validation loss: {best_validation_loss:.4f}"
    )

    model_path = output_path / "model.pth"
    model = load_model(
        model=model,
        model_path=model_path,
        device=device
    )

    recalculated_validation_loss, _ = evaluate_model(
        model=model,
        dataloader=validation_dataloader,
        loss_function=loss_function,
        device=device
    )

    print(f"Recalculated validation loss: {recalculated_validation_loss:.4f}")

    return model, history


def evaluate_model(model, dataloader, loss_function, device):
    model.eval()
    loss_sum = 0
    total_weight_sum = 0
    samples = 0
    true_predictions = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            loss = loss_function(output, labels)

            if loss_function.weight is None:
                batch_weight = len(labels)
            else:
                batch_weights = loss_function.weight[labels]
                batch_weight = batch_weights.sum().item()
            loss_sum += loss.item() * batch_weight
            predictions = torch.argmax(output, dim=1)
            samples += len(labels)
            total_weight_sum += batch_weight
            true_predictions += (predictions == labels).sum().item()

    average_loss = loss_sum / total_weight_sum
    accuracy = true_predictions / samples
    
    return average_loss, accuracy