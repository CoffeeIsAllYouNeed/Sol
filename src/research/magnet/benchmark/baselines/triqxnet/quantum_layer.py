import pennylane as qml

N_QUBITS = 4
LAYERS = 2

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def qnode(weights, inputs=None):
    qml.templates.AmplitudeEmbedding(features=inputs, wires=range(N_QUBITS), normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


def build_quantum_layer(
        name: str
    ) -> qml.qnn.KerasLayer:

    weight_shapes = {"weights": (LAYERS, N_QUBITS, 3)}
    return qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=N_QUBITS, name=name)
