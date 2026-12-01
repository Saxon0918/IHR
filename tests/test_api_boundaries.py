import pytest
from ihr.api import oracle_reconstruct
from ihr.data import Graph


def test_noiseless_structure_oracle_rejects_noisy_input_contract():
    with pytest.raises(NotImplementedError, match="noiseless"):
        oracle_reconstruct(Graph(3, [(0, 1)]), {"rho": .2, "pi": {3: .1}, "higher_edges": set()},
                           {"method": "oracle_z", "inference": {"noise": {"s": .9, "f": .01}}})
