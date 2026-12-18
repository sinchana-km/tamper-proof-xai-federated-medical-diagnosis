from collections import OrderedDict
import os
import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from models.fusion_model import MultiModalFusionNet
from federated.utils import BlockchainBridge, compute_weights_sha256


def load_hospital_partition(hospital_id: int, num_samples: int = 32):
    """Loads hospital_i partition from data/hospital_i if present, else generates non-IID synthetic data."""
    partition_file = os.path.join("data", f"hospital_{hospital_id}", "dataset.pt")
    if os.path.exists(partition_file):
        data = torch.load(partition_file)
        dataset = TensorDataset(data["images"], data["text_embs"], data["tabular"], data["labels"])
    else:
        torch.manual_seed(100 + hospital_id)
        images = torch.randn(num_samples, 3, 128, 128)
        text_embs = torch.randn(num_samples, 768)
        tabular = torch.randn(num_samples, 8)
        labels = (torch.randint(0, 4, (num_samples,)) + hospital_id) % 4
        dataset = TensorDataset(images, text_embs, tabular, labels)

    train_len = int(0.8 * len(dataset))
    val_len = len(dataset) - train_len
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_len, val_len])
    return DataLoader(train_ds, batch_size=8, shuffle=True), DataLoader(val_ds, batch_size=8)


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, hospital_id: int):
        self.hospital_id = f"Hospital_{hospital_id}"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultiModalFusionNet(num_tabular_features=8, num_classes=4).to(self.device)
        self.trainloader, self.valloader = load_hospital_partition(hospital_id)
        self.bridge = BlockchainBridge()

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        server_round = int(config.get("server_round", 1))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for imgs, txts, tabs, labels in self.trainloader:
            imgs, txts, tabs, labels = (
                imgs.to(self.device),
                txts.to(self.device),
                tabs.to(self.device),
                labels.to(self.device),
            )
            optimizer.zero_grad()
            loss = criterion(self.model(imgs, txts, tabs), labels)
            loss.backward()
            optimizer.step()

        updated_weights = self.get_parameters(config={})
        weight_hash = compute_weights_sha256(updated_weights)
        receipt = self.bridge.log_model_hash(server_round, self.hospital_id, weight_hash)

        return updated_weights, len(self.trainloader.dataset), {
            "hospital_id": self.hospital_id,
            "weight_hash": weight_hash,
            "blockchain_latency_ms": receipt["latency_ms"],
        }

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        criterion = nn.CrossEntropyLoss()
        self.model.eval()
        loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, txts, tabs, labels in self.valloader:
                imgs, txts, tabs, labels = (
                    imgs.to(self.device),
                    txts.to(self.device),
                    tabs.to(self.device),
                    labels.to(self.device),
                )
                outputs = self.model(imgs, txts, tabs)
                loss += criterion(outputs, labels).item() * labels.size(0)
                correct += (torch.argmax(outputs, dim=1) == labels).sum().item()
                total += labels.size(0)
        return float(loss / total), total, {"accuracy": float(correct / total)}
