import hashlib
import json
import os
import time
from typing import List
import numpy as np
from web3 import Web3

RPC_URL = os.getenv("ETH_RPC_URL", "http://127.0.0.1:8545")
CONTRACT_ADDRESS = os.getenv("AUDIT_CONTRACT_ADDRESS", "0x5FbDB2315678afecb367f032d93F642f64180aa3")
LOCAL_LEDGER_PATH = os.path.join("data", "blockchain_audit_ledger.json")

AUDIT_ABI = [
    {
        "inputs": [
            {"internalType": "uint256", "name": "_round", "type": "uint256"},
            {"internalType": "string", "name": "_hospitalId", "type": "string"},
            {"internalType": "string", "name": "_weightHash", "type": "string"}
        ],
        "name": "logModelUpdate",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "uint256", "name": "_round", "type": "uint256"},
            {"internalType": "string", "name": "_hospitalId", "type": "string"},
            {"internalType": "string", "name": "_candidateHash", "type": "string"}
        ],
        "name": "verifyModelHash",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "view",
        "type": "function"
    }
]


def compute_weights_sha256(parameters: List[np.ndarray]) -> str:
    """Computes a deterministic SHA-256 fingerprint across model weight tensors."""
    hasher = hashlib.sha256()
    for arr in parameters:
        hasher.update(np.ascontiguousarray(arr).tobytes())
    return hasher.hexdigest()


class BlockchainBridge:
    def __init__(self):
        self.w3 = Web3(Web3.HTTPProvider(RPC_URL))
        self.connected = self.w3.is_connected()
        self.contract = None
        if self.connected and Web3.is_address(CONTRACT_ADDRESS):
            try:
                self.contract = self.w3.eth.contract(
                    address=Web3.to_checksum_address(CONTRACT_ADDRESS),
                    abi=AUDIT_ABI,
                )
            except Exception:
                self.connected = False

    def log_model_hash(self, round_num: int, hospital_id: str, weight_hash: str) -> dict:
        start = time.perf_counter()
        if self.connected and self.contract:
            try:
                account = self.w3.eth.accounts[0]
                tx_hash = self.contract.functions.logModelUpdate(
                    round_num, hospital_id, weight_hash
                ).transact({"from": account})
                receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
                return {
                    "network": "hardhat_ethereum",
                    "tx_hash": receipt.transactionHash.hex(),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                }
            except Exception:
                pass

        os.makedirs(os.path.dirname(LOCAL_LEDGER_PATH), exist_ok=True)
        records = []
        if os.path.exists(LOCAL_LEDGER_PATH):
            with open(LOCAL_LEDGER_PATH, "r", encoding="utf-8") as f:
                records = json.load(f)

        prev_hash = records[-1]["block_hash"] if records else "0" * 64
        entry = {
            "round": round_num,
            "hospital_id": hospital_id,
            "weight_hash": weight_hash,
            "prev_hash": prev_hash,
            "timestamp": time.time(),
        }
        entry["block_hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        records.append(entry)
        with open(LOCAL_LEDGER_PATH, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        return {
            "network": "local_hash_chain",
            "tx_hash": entry["block_hash"],
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    def verify_model_hash(self, round_num: int, hospital_id: str, candidate_hash: str) -> bool:
        if self.connected and self.contract:
            try:
                return self.contract.functions.verifyModelHash(
                    round_num, hospital_id, candidate_hash
                ).call()
            except Exception:
                pass

        if not os.path.exists(LOCAL_LEDGER_PATH):
            return False
        with open(LOCAL_LEDGER_PATH, "r", encoding="utf-8") as f:
            records = json.load(f)
        for rec in reversed(records):
            if rec["round"] == round_num and rec["hospital_id"] == hospital_id:
                return rec["weight_hash"] == candidate_hash
        return False
