import torch
import torch.nn as nn

try:
    import pennylane as qml
except ImportError as exc:
    qml = None
    _PENNYLANE_IMPORT_ERROR = exc
else:
    _PENNYLANE_IMPORT_ERROR = None


class HybridQuantumClassifier(nn.Module):
    """A compact hybrid QML classifier for binary image classification."""

    def __init__(self, n_qubits=4, n_quantum_layers=2):
        super().__init__()
        if qml is None:
            raise ImportError(
                "PennyLane is required for HybridQuantumClassifier. Install it with: pip install pennylane"
            ) from _PENNYLANE_IMPORT_ERROR

        self.n_qubits = n_qubits
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def circuit(inputs, weights):
            # Angle embedding maps four image features to four qubits.
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            # Variational entangling block.
            for layer in range(n_quantum_layers):
                for i in range(n_qubits):
                    qml.Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_quantum_layers, n_qubits, 3)}
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        self.classifier = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        q_out = torch.stack([self.quantum_layer(sample) for sample in x])
        return self.classifier(q_out)
