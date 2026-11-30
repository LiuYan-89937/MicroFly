"""Wait for atomic observations while preserving the existing ordered cache engine."""
import json
import os
import time

from tools.expert_posttraining.features import ExpertRoute


def producer_failed(status_path):
    state = json.loads(status_path.read_text())
    if state['status'] in ('failed', 'paused'):
        return True
    if state['status'] == 'running':
        try:
            os.kill(state['pid'], 0)
        except ProcessLookupError:
            return True
    return False


class RenderedRoute(ExpertRoute):
    def __init__(self, route, *, observation_contract, horizon_s, status_path, stop_path, poll_s):
        metadata = route.sequence.parent/'observations.json'
        while not metadata.exists():
            if stop_path.exists() or producer_failed(status_path):
                raise InterruptedError('Observation producer stopped before this route was committed.')
            if json.loads(status_path.read_text())['status'] == 'complete':
                raise ValueError(f'Rendering completed without required observation: {metadata}')
            time.sleep(poll_s)
        super().__init__(route, observation_contract=observation_contract, horizon_s=horizon_s)
