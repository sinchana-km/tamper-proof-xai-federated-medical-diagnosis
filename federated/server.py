import os
import sys
from typing import Dict, List, Optional, Tuple, Union

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flwr as fl
from flwr.common import Context, FitRes, Parameters, Scalar, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from federated.client import HospitalClient
from federated.utils import BlockchainBridge, compute_weights_sha256


class TamperProofFedAvg(fl.server.strategy.FedAvg):
    """Verifies every hospital's SHA-256 weight hash against the blockchain before FedAvg aggregation."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bridge = BlockchainBridge()

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        verified_results = []
        rejected = 0

        for proxy, fit_res in results:
            hospital_id = str(fit_res.metrics.get("hospital_id", "unknown"))
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            candidate_hash = compute_weights_sha256(ndarrays)

            if self.bridge.verify_model_hash(server_round, hospital_id, candidate_hash):
                print(f"[Round {server_round}] VERIFIED {hospital_id} | SHA-256: {candidate_hash[:16]}...")
                verified_results.append((proxy, fit_res))
            else:
                print(f"[Round {server_round}] TAMPERING DETECTED from {hospital_id} — rejected.")
                rejected += 1

        if not verified_results:
            return None, {"verified_clients": 0, "rejected_clients": rejected}

        aggregated_params, metrics = super().aggregate_fit(server_round, verified_results, failures)
        if aggregated_params is not None:
            global_hash = compute_weights_sha256(parameters_to_ndarrays(aggregated_params))
            self.bridge.log_model_hash(server_round, "Global_Server", global_hash)
            metrics["global_model_hash"] = global_hash
            metrics["verified_clients"] = len(verified_results)
            metrics["rejected_clients"] = rejected

        return aggregated_params, metrics


def client_fn(context: Context):
    partition_id = int(context.node_config.get("partition-id", 0))
    return HospitalClient(hospital_id=partition_id + 1).to_client()


def weighted_average(metrics):
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


if __name__ == "__main__":
    strategy = TamperProofFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=5,
        on_fit_config_fn=lambda r: {"server_round": r},
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.simulation.run_simulation(
        server_app=fl.server.ServerApp(
            config=fl.server.ServerConfig(num_rounds=3),
            strategy=strategy,
        ),
        client_app=fl.client.ClientApp(client_fn=client_fn),
        num_supernodes=5,
    )
