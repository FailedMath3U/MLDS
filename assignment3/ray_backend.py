"""Short-lived Ray Core actors with a bounded number of resident clients."""
import os
from time import monotonic, sleep

import ray

from fedavg import cpu_setup, train_client


@ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)
class Client:
    def __init__(self, shard):
        cpu_setup()
        self.shard = shard

    def fit(self, state, round_id, config, fail, delay):
        if fail:
            raise RuntimeError("Injected failure before round commit")
        if delay:
            sleep(delay)
        return train_client(state, self.shard, round_id, config)

    def probe(self, duration):
        start = monotonic()
        sleep(duration)
        return start, monotonic()


class RayBackend:
    def __init__(self, slots):
        if slots < 1:
            raise ValueError("Ray needs at least one CPU slot")
        self.slots = slots

    def __enter__(self):
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        ray.init(num_cpus=self.slots, num_gpus=0, include_dashboard=False, log_to_driver=False)
        return self

    def __exit__(self, *_):
        ray.shutdown()

    def check_overlap(self, shards):
        actors = [Client.remote(shard) for shard in shards]
        try:
            ray.get([actor.probe.remote(0) for actor in actors], timeout=120)
            spans = ray.get([actor.probe.remote(0.5) for actor in actors], timeout=120)
            return min(end for _, end in spans) - max(start for start, _ in spans)
        finally:
            for actor in actors:
                ray.kill(actor, no_restart=True)

    def __call__(self, state, shards, ids, round_id, config, fail_writer=None, delays=None):
        snapshot = ray.put(state)
        waiting = [(writer, 0) for writer in ids]
        active, updates = {}, []
        try:
            while waiting or active:
                while waiting and len(active) < self.slots:
                    writer, retries = waiting.pop(0)
                    dispatch = monotonic()
                    actor = Client.remote(shards[writer])
                    ref = actor.fit.remote(snapshot, round_id, config,
                                           writer == fail_writer and retries == 0,
                                           (delays or {}).get(writer, 0))
                    active[ref] = (actor, writer, retries, dispatch)
                ready, _ = ray.wait(list(active), num_returns=1, timeout=120)
                if not ready:
                    raise TimeoutError(f"Ray client update timed out in round {round_id}")
                ref = ready[0]
                actor, writer, retries, dispatch = active.pop(ref)
                try:
                    result = ray.get(ref)
                except ray.exceptions.RayError:
                    if retries:
                        raise
                    waiting.insert(0, (writer, retries + 1))
                else:
                    result.update(dispatch=dispatch, collect=monotonic(), retries=retries)
                    updates.append(result)
                finally:
                    ray.kill(actor, no_restart=True)
        finally:
            for actor, _, _, _ in active.values():
                ray.kill(actor, no_restart=True)
        return updates
