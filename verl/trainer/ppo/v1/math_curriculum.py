# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Online sampling for single-turn math GRPO with one reward per completion."""

import hashlib
import json
import random
import uuid
from collections import Counter

from verl.utils.dataset.rl_dataset import collate_fn


class MathCurriculum:
    """Checkpointable single-prompt loader. Make each decision at dispatch, without worker prefetch."""

    def __init__(self, dataset, n, seed, penalized_keep=0.5, wrong_keep=0.25):
        if not len(dataset) or n < 2:
            raise ValueError("Math curriculum requires a nonempty dataset and rollout.n >= 2")
        if not (0 < penalized_keep < 1 and 0 < wrong_keep < 1):
            raise ValueError("Math curriculum keep probabilities must be strictly between zero and one")
        self.dataset = dataset
        self.n = n
        self.keep = {"paused": 0.0, "penalized": penalized_keep, "partial": 1.0, "wrong": wrong_keep}
        self.rng = random.Random(seed)
        self.order = list(range(len(dataset)))
        self.cursor = 0
        self.round = 1
        self.keys = {}
        self.latest = {}
        self.pending = {}
        self.dispatched = 0
        self.counts = Counter()

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            if self.cursor == len(self.order):
                if all(self.latest.get(k, (0, None))[1] == "paused" for k in self.keys.values()):
                    raise RuntimeError(
                        "All math prompts are paused after full-reward rollouts. No eligible prompts remain."
                    )
                self.round += 1
                self.rng.shuffle(self.order)
                self.cursor = 0

            index = self.order[self.cursor]
            self.cursor += 1
            row = None
            if index not in self.keys:
                row = self.dataset[index]
                # Identical questions with different reference answers must remain independent.
                identity = json.dumps([row["raw_prompt"], row.get("reward_model")], sort_keys=True)
                self.keys[index] = hashlib.sha256(identity.encode()).hexdigest()
            key = self.keys[index]
            category = self.latest.get(key, (0, None))[1]
            if category and (self.round > 1 or category == "paused"):
                if self.rng.random() >= self.keep[category]:
                    self.counts["skipped_" + category] += 1
                    continue

            uid = str(uuid.uuid4())
            self.dispatched += 1
            self.pending[uid] = (self.dispatched, key)
            return collate_fn([{**(row if row is not None else self.dataset[index]), "uid": uid}])

    def observe(self, uid, rewards, accuracy):
        # Finished groups can be seen again after restoring TransferQueue from a checkpoint.
        if uid not in self.pending:
            return
        if len(rewards) != self.n or len(accuracy) != self.n or any(a not in (0, 1) for a in accuracy):
            raise ValueError(f"Math curriculum needs {self.n} complete binary acc labels and rewards for {uid}")
        if all(accuracy):
            category = "paused" if all(r == 1 for r in rewards) else "penalized"
        else:
            category = "partial" if any(accuracy) else "wrong"
        sequence, key = self.pending.pop(uid)
        # An older async rollout may finish after a newer attempt at the same question.
        if sequence > self.latest.get(key, (0, None))[0]:
            self.latest[key] = (sequence, category)
        self.counts["observed_" + category] += 1
        self.counts["variable_reward"] += int(min(rewards) != max(rewards))

    def step_metrics(self):
        pool = Counter(category for _, category in self.latest.values())
        observed = sum(self.counts["observed_" + c] for c in self.keep)
        metrics = {"round": self.round, "variable_reward_fraction": self.counts["variable_reward"] / max(observed, 1)}
        for category in self.keep:
            metrics["pool_" + category] = pool[category]
            for prefix in ("observed_", "skipped_"):
                metrics[prefix + category] = self.counts[prefix + category]
        self.counts.clear()
        return {"training/curriculum/" + k: v for k, v in metrics.items()}

    def state_dict(self):
        return {
            "math_curriculum": 1,
            "rng": self.rng.getstate(),
            "order": self.order.copy(),
            "cursor": self.cursor,
            "round": self.round,
            "keys": self.keys.copy(),
            "latest": self.latest.copy(),
            "pending": self.pending.copy(),
            "dispatched": self.dispatched,
        }

    def load_state_dict(self, state):
        if state.get("math_curriculum") != 1 or len(state["order"]) != len(self.dataset):
            raise ValueError("Resume math curriculum with a matching curriculum checkpoint and the same ranked dataset")
        self.rng.setstate(state["rng"])
        self.order = state["order"].copy()
        self.cursor = state["cursor"]
        self.round = state["round"]
        self.keys = state["keys"].copy()
        self.latest = state["latest"].copy()
        self.pending = state["pending"].copy()
        self.dispatched = state["dispatched"]
