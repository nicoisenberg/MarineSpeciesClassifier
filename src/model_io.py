import torch

def save_model(model, output_path):
    model_parameters = model.state_dict()
    torch.save(model_parameters, output_path / "model.pth")

def load_model(model, model_path, device):
    model_parameters = torch.load(model_path, weights_only=True, map_location=device)
    model.load_state_dict(model_parameters)
    model.eval()
    return model