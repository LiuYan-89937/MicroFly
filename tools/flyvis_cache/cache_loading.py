"""Bounded CPU preparation of ordered route batches for frozen feature extraction."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from .continuous_data import ContinuousRoute


@dataclass(frozen=True)
class PreparedRouteBatch:
    cursors: tuple
    length: int
    parts: list
    depth: torch.Tensor
    supervised: torch.Tensor
    elapsed: torch.Tensor


def route_batches(routes, progress, contract, horizon_s, batch_size, chunk_frames, workers,
                  route_loader=ContinuousRoute):
    # Preparation has its own cursor. Only the consumer commits frames and recurrent states.
    slots = [{'route_index': slot['route_index'], 'frame': slot['frame']}
             for slot in progress['slots']]
    next_route = progress['next_route']
    loaded = {}

    def load(index):
        return index, route_loader(routes[index], observation_contract=contract, horizon_s=horizon_s)

    while slots or next_route < len(routes):
        while len(slots) < batch_size and next_route < len(routes):
            slots.append({'route_index': next_route, 'frame': 0})
            next_route += 1
        missing = [slot['route_index'] for slot in slots if slot['route_index'] not in loaded]
        loaded.update(workers.map(load, missing))
        length = min(chunk_frames, *(max(routes[slot['route_index']].label_frames)+1-slot['frame']
                                     for slot in slots))

        def prepare(slot):
            return next(loaded[slot['route_index']].chunks(length, start_frame=slot['frame']))

        parts = list(workers.map(prepare, slots))
        yield PreparedRouteBatch(
            tuple((slot['route_index'], slot['frame']) for slot in slots), length, parts,
            torch.stack([part['depth_m'] for part in parts]),
            torch.stack([part['supervised'] for part in parts]),
            torch.stack([part['elapsed_s'] for part in parts]))
        remaining = []
        for slot in slots:
            slot['frame'] += length
            if slot['frame'] == max(routes[slot['route_index']].label_frames)+1:
                del loaded[slot['route_index']]
            else:
                remaining.append(slot)
        slots = remaining


class PrefetchedRouteBatches:
    """Prepare one next batch while the consumer extracts the current batch's features."""

    def __init__(self, routes, progress, contract, config, horizon_s, *, route_loader=ContinuousRoute):
        self.workers = ThreadPoolExecutor(max_workers=config.cache_loader_workers,
                                          thread_name_prefix='cache-reader')
        self.coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cache-prefetch')
        cursor = {'slots': [dict(slot) for slot in progress['slots']], 'next_route': progress['next_route']}
        self.iterator = route_batches(routes, cursor, contract, horizon_s,
                                      config.cache_route_batch_size, config.cache_chunk_frames, self.workers, route_loader)
        self.pending = None

    def __enter__(self):
        self.pending = self.coordinator.submit(next, self.iterator, None)
        return self

    def __next__(self):
        batch = self.pending.result()
        if batch is None:
            raise StopIteration
        self.pending = self.coordinator.submit(next, self.iterator, None)
        return batch

    def __exit__(self, *_):
        self.coordinator.shutdown(wait=True, cancel_futures=True)
        self.iterator.close()
        self.workers.shutdown(wait=True, cancel_futures=True)
