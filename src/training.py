import torch


def train_model(model, training_dataloader, validation_dataloader, loss_function, optimizer, epochs, device):
    history = {
        "training_loss": [],
        "validation_loss": [],
        "training_accuracy": [],
        "validation_accuracy": []
    }
    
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