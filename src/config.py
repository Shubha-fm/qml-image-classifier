from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    random_seed: int = 42
    n_qubits: int = 4
    n_quantum_layers: int = 2
    batch_size: int = 16
    epochs: int = 12
    learning_rate: float = 0.01
    test_size: float = 0.25
    output_dir: Path = Path("outputs")
    binary_digits: tuple[int, int] = (0, 1)
