import sys
from types import SimpleNamespace

import pytest

from scripts.analysis.ling3_local_eval import LocalServer, request_seed


def test_request_seed_is_paired_across_variants_and_distinguishes_samples_turns():
    assert request_seed("game", 0, 0) == request_seed("game", 0, 0)
    assert len({request_seed("game", s, t) for s in (0, 1) for t in range(50)}) == 100
    assert request_seed("game", 0, 0) != request_seed("another_game", 0, 0)


@pytest.mark.asyncio
async def test_local_adapter_keeps_raw_tokens_and_sets_paired_seeds(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kwargs: kwargs))

    class Engine:
        def __init__(self):
            self.requests = []

        async def generate(self, **kwargs):
            self.requests.append(kwargs)
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[10, 11])])

    engines = [Engine(), Engine()]
    servers = [LocalServer(engine, "game", 1, (8, None)) for engine in engines]
    params = dict(temperature=0.6, top_p=0.95, top_k=-1, max_tokens=128)
    for server in servers:
        a = await server.generate("uuid", [1, 2, 3], params)
        assert a.token_ids == [10, 11]
        await server.generate("uuid", [1, 2, 3, 10, 11], params)
    assert engines[0].requests == engines[1].requests
    assert engines[0].requests[0]["prompt"]["prompt_token_ids"] == [1, 2, 3]
    assert engines[0].requests[0]["sampling_params"]["seed"] != engines[0].requests[1]["sampling_params"]["seed"]
    assert "seed" not in params
