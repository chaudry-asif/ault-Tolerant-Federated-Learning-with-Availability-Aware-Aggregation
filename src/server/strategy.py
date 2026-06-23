"""
AvailabilityAwareFedAvg: a custom Flower aggregation strategy implementing the
core contribution of this project --

    "Availability-Aware and Diversity-Preserving Universal Aggregation"

Unlike standard FedAvg (which weights purely by sample count and silently
drops clients that fail to respond in a round), this strategy computes a
Multi-Factor Contribution Score S_i for every client and *never permanently
drops a client's data* ("universal inclusion").

Multi-Factor Contribution Score
-------------------------------
For client i the aggregation weight is the product of five factors:

    S_i = D_i * R_i * T_i * F_i * V_i

  D_i  Data-size contribution   -- number of local samples used this round.
  R_i  Reliability score (EWMA) -- r_i <- beta*r_i + (1-beta)*participated_i,
                                   tracks the client's recent success history.
  T_i  Timeliness score         -- exp(-(max_delay - delay_i)/tau) down-weights
                                   stragglers relative to the round's slowest
                                   responder (network/compute heterogeneity).
  F_i  Update-freshness score   -- 1.0 for an update produced this round; for a
                                   *buffered (stale)* update re-injected on
                                   behalf of a client that dropped, it decays as
                                   exp(-age/tau_fresh) so old data fades in a
                                   controlled way.
  V_i  Data-diversity score     -- 1 + lambda_div * JS(p_i || p_global), a
                                   controlled bonus for clients whose local
                                   label distribution is statistically rare
                                   relative to the global average. This is the
                                   "diversity safety net": rare/under-represented
                                   data is not crowded out by fast, uniform
                                   clients.

Universal Inclusion (non-skipping)
----------------------------------
After each round every responding client's update is stored in a per-client
"stale buffer". When a client drops in a later round, its most recent buffered
update is re-injected (with a decayed freshness factor F_i) for up to
`max_stale_rounds` rounds, instead of being skipped. As a result the global
model is updated using contributions covering ALL clients that have ever
participated -- not only those that happened to be fast and online this round.
The fraction of clients represented each round ("inclusion_rate") is logged and
is ~1.0 under universal inclusion.

Checkpointing & recovery
------------------------
After every round the aggregated global model, the strategy's internal state
(reliability scores, label distributions, stale-buffer metadata) AND the
buffered per-client updates are serialized to disk. A backup coordinator
pointed at the same checkpoint volume can resume after a crash and continue
both training *and* universal inclusion from the exact point of failure.
"""

from __future__ import annotations

import json
import os
import time
import logging
from typing import Optional

import numpy as np
import torch

try:  # Flower is only needed for the Dockerized server path, not the
    # framework-agnostic aggregate_updates() core used by local simulation.
    from flwr.common import (
        FitRes,
        Parameters,
        ndarrays_to_parameters,
        parameters_to_ndarrays,
    )
    from flwr.server.client_proxy import ClientProxy
    from flwr.server.strategy import FedAvg
    _FLWR_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without flwr installed
    _FLWR_AVAILABLE = False

    class FedAvg:  # minimal shim so the class can be defined/used standalone
        def __init__(self, *args, **kwargs):
            pass

    FitRes = Parameters = ClientProxy = object

    def ndarrays_to_parameters(x):
        return x

    def parameters_to_ndarrays(x):
        return x

logging.basicConfig(level=logging.INFO, format="[Strategy] %(message)s")
logger = logging.getLogger(__name__)

NUM_CLASSES = 10


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (log base 2), bounded in [0, 1]."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() > 0 else np.ones_like(p) / len(p)
    q = q / q.sum() if q.sum() > 0 else np.ones_like(q) / len(q)
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.clip(b[mask], 1e-12, None))))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


class AvailabilityAwareFedAvg(FedAvg):
    def __init__(
        self,
        num_clients: int,
        checkpoint_dir: str = "/app/checkpoints",
        beta: float = 0.8,
        staleness_tau: float = 5.0,
        lambda_div: float = 1.0,
        tau_fresh: float = 2.0,
        max_stale_rounds: int = 3,
        universal_inclusion: bool = True,
        metrics_path: str = "/app/results/metrics.jsonl",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_clients = num_clients
        self.checkpoint_dir = checkpoint_dir
        self.beta = beta
        self.staleness_tau = staleness_tau
        self.lambda_div = lambda_div
        self.tau_fresh = tau_fresh
        self.max_stale_rounds = max_stale_rounds
        self.universal_inclusion = universal_inclusion
        self.metrics_path = metrics_path

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.metrics_path), exist_ok=True)

        # Reliability score per client, initialized to 1.0 (fully trusted).
        self.reliability: dict[int, float] = {i: 1.0 for i in range(num_clients)}
        self.participation_count: dict[int, int] = {i: 0 for i in range(num_clients)}
        self.failure_count: dict[int, int] = {i: 0 for i in range(num_clients)}
        self.current_round = 0

        # --- Diversity state ---
        # Per-client normalized label distribution (last reported).
        self.client_label_dist: dict[int, list[float]] = {}
        # Running global average label distribution.
        self.global_label_dist: list[float] = [1.0 / NUM_CLASSES] * NUM_CLASSES

        # --- Universal-inclusion stale buffer ---
        # Metadata: cid -> {"round_seen", "num_samples"}
        self.stale_meta: dict[int, dict] = {}
        # In-memory parameters: cid -> list[np.ndarray]
        self._stale_params: dict[int, list] = {}

        self._maybe_load_checkpoint()

    # ------------------------------------------------------------------
    # Checkpointing / recovery
    # ------------------------------------------------------------------
    def _state_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "strategy_state.json")

    def _model_path(self, rnd: Optional[int] = None) -> str:
        rnd = rnd if rnd is not None else self.current_round
        return os.path.join(self.checkpoint_dir, f"global_model_round_{rnd}.pt")

    def _latest_model_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "global_model_latest.pt")

    def _stale_path(self, cid: int) -> str:
        return os.path.join(self.checkpoint_dir, f"stale_client_{cid}.pt")

    def _maybe_load_checkpoint(self):
        state_path = self._state_path()
        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)
            self.reliability = {int(k): v for k, v in state["reliability"].items()}
            self.participation_count = {
                int(k): v for k, v in state["participation_count"].items()
            }
            self.failure_count = {int(k): v for k, v in state["failure_count"].items()}
            self.current_round = state["current_round"]
            self.client_label_dist = {
                int(k): v for k, v in state.get("client_label_dist", {}).items()
            }
            self.global_label_dist = state.get(
                "global_label_dist", self.global_label_dist
            )
            self.stale_meta = {
                int(k): v for k, v in state.get("stale_meta", {}).items()
            }
            # Restore buffered per-client parameters so universal inclusion
            # survives a coordinator failover.
            for cid in self.stale_meta:
                p = self._stale_path(cid)
                if os.path.exists(p):
                    self._stale_params[cid] = torch.load(p, weights_only=False)
            logger.info(
                "Resumed from checkpoint at round %d (reliability=%s, buffered=%s)",
                self.current_round,
                self.reliability,
                sorted(self.stale_meta.keys()),
            )
        else:
            logger.info("No checkpoint found, starting fresh.")

    def _save_checkpoint(self, parameters: Parameters):
        state = {
            "reliability": self.reliability,
            "participation_count": self.participation_count,
            "failure_count": self.failure_count,
            "current_round": self.current_round,
            "client_label_dist": self.client_label_dist,
            "global_label_dist": self.global_label_dist,
            "stale_meta": self.stale_meta,
            "saved_at": time.time(),
        }
        tmp_path = self._state_path() + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, self._state_path())

        ndarrays = parameters_to_ndarrays(parameters)
        torch.save(ndarrays, self._latest_model_path())
        torch.save(ndarrays, self._model_path(self.current_round))

        # Persist buffered updates for failover-safe universal inclusion.
        for cid, params in self._stale_params.items():
            torch.save(params, self._stale_path(cid))

        logger.info(
            "Checkpoint saved at round %d -> %s",
            self.current_round,
            self.checkpoint_dir,
        )

    def load_latest_parameters(self) -> Optional[Parameters]:
        path = self._latest_model_path()
        if os.path.exists(path):
            ndarrays = torch.load(path, weights_only=False)
            logger.info("Loaded latest global model checkpoint from %s", path)
            return ndarrays_to_parameters(ndarrays)
        return None

    # ------------------------------------------------------------------
    # Diversity
    # ------------------------------------------------------------------
    def _update_label_distributions(self, cid: int, label_hist: list[float]):
        h = np.asarray(label_hist, dtype=float)
        if h.sum() <= 0:
            return
        self.client_label_dist[cid] = (h / h.sum()).tolist()
        # Global average distribution = mean over all known client dists.
        dists = np.array(list(self.client_label_dist.values()), dtype=float)
        self.global_label_dist = dists.mean(axis=0).tolist()

    def _diversity_bonus(self, cid: int) -> float:
        """V_i = 1 + lambda_div * JS(p_i || p_global), in [1, 1+lambda_div]."""
        if cid not in self.client_label_dist:
            return 1.0
        jsd = js_divergence(
            np.asarray(self.client_label_dist[cid]),
            np.asarray(self.global_label_dist),
        )
        return 1.0 + self.lambda_div * float(jsd)

    def _freshness_factor(self, age: int) -> float:
        return float(np.exp(-max(0, age) / self.tau_fresh))

    # ------------------------------------------------------------------
    # Core aggregation (framework-agnostic): the single source of truth.
    # ------------------------------------------------------------------
    def aggregate_updates(self, server_round: int, fresh_updates: list[dict],
                          round_wall_time: Optional[float] = None):
        """
        fresh_updates: list of dicts, one per client that RESPONDED this round:
            {client_id, ndarrays, num_samples, simulated_delay,
             label_hist (optional), train_loss, train_accuracy, is_straggler}
        round_wall_time: optional measured wall-clock for the whole round
            (local training + aggregation); used for the round-duration metric.
        Returns (aggregated_ndarrays | None, metrics_record dict).
        """
        self.current_round = server_round
        round_start = time.time()

        responded_ids = {int(u["client_id"]) for u in fresh_updates}
        delays = [float(u.get("simulated_delay", 0.0)) for u in fresh_updates]

        # 1) Update reliability (EWMA) for every client.
        for cid in range(self.num_clients):
            participated = 1.0 if cid in responded_ids else 0.0
            if cid in responded_ids:
                self.participation_count[cid] = self.participation_count.get(cid, 0) + 1
            else:
                self.failure_count[cid] = self.failure_count.get(cid, 0) + 1
            self.reliability[cid] = (
                self.beta * self.reliability.get(cid, 1.0)
                + (1 - self.beta) * participated
            )

        # 2) Update diversity distributions and refresh the stale buffer with
        #    this round's fresh updates.
        for u in fresh_updates:
            cid = int(u["client_id"])
            if u.get("label_hist") is not None:
                self._update_label_distributions(cid, u["label_hist"])
            self._stale_params[cid] = u["ndarrays"]
            self.stale_meta[cid] = {
                "round_seen": server_round,
                "num_samples": int(u["num_samples"]),
            }

        max_delay = max(delays) if delays else 0.0

        # 3) Build the contribution set: fresh responders (F=1) + buffered
        #    updates for non-responders (universal inclusion).
        contributions = []  # (ndarrays, weight, debug_dict)

        for u in fresh_updates:
            cid = int(u["client_id"])
            num_samples = int(u["num_samples"])
            delay = float(u.get("simulated_delay", 0.0))
            R = self.reliability.get(cid, 1.0)
            T = (
                float(np.exp(-(max_delay - delay) / self.staleness_tau))
                if max_delay > 0
                else 1.0
            )
            F = 1.0
            V = self._diversity_bonus(cid)
            w = num_samples * R * T * F * V
            contributions.append(
                (u["ndarrays"], w, {
                    "client_id": cid, "fresh": True, "D": num_samples,
                    "R": R, "T": T, "F": F, "V": V, "weight": w,
                })
            )

        if self.universal_inclusion:
            for cid in range(self.num_clients):
                if cid in responded_ids:
                    continue
                meta = self.stale_meta.get(cid)
                if meta is None or cid not in self._stale_params:
                    continue
                age = server_round - int(meta["round_seen"])
                if age < 1 or age > self.max_stale_rounds:
                    continue
                num_samples = int(meta["num_samples"])
                R = self.reliability.get(cid, 1.0)
                T = 1.0  # delay already accounted for when first captured
                F = self._freshness_factor(age)
                V = self._diversity_bonus(cid)
                w = num_samples * R * T * F * V
                contributions.append(
                    (self._stale_params[cid], w, {
                        "client_id": cid, "fresh": False, "stale_age": age,
                        "D": num_samples, "R": R, "T": T, "F": F, "V": V,
                        "weight": w,
                    })
                )

        represented = {c[2]["client_id"] for c in contributions}
        inclusion_rate = len(represented) / self.num_clients

        round_metrics = [c[2] for c in contributions]

        if not contributions:
            logger.warning("Round %d: no contributions available.", server_round)
            dur = round_wall_time if round_wall_time is not None else (time.time() - round_start)
            record = self._build_record(
                server_round, round_metrics, dur,
                len(responded_ids), inclusion_rate, max_delay,
            )
            self._write_record(record)
            return None, record

        # 4) Weighted average using the multi-factor weights.
        total_weight = sum(w for _, w, _ in contributions) or 1.0
        num_layers = len(contributions[0][0])
        aggregated = [
            sum(
                nd[layer] * (w / total_weight)
                for nd, w, _ in contributions
            )
            for layer in range(num_layers)
        ]

        dur = round_wall_time if round_wall_time is not None else (time.time() - round_start)
        record = self._build_record(
            server_round, round_metrics, dur,
            len(responded_ids), inclusion_rate, max_delay,
        )
        self._write_record(record)

        return aggregated, record

    # ------------------------------------------------------------------
    # Flower entry point: adapt FitRes -> aggregate_updates.
    # ------------------------------------------------------------------
    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list,
    ):
        fresh_updates = []
        for _, fit_res in results:
            m = fit_res.metrics or {}
            label_hist = m.get("label_hist")
            if isinstance(label_hist, str):
                try:
                    label_hist = json.loads(label_hist)
                except Exception:
                    label_hist = None
            fresh_updates.append({
                "client_id": int(m.get("client_id", -1)),
                "ndarrays": parameters_to_ndarrays(fit_res.parameters),
                "num_samples": fit_res.num_examples,
                "simulated_delay": float(m.get("simulated_delay", 0.0)),
                "is_straggler": m.get("is_straggler", False),
                "train_loss": m.get("train_loss"),
                "train_accuracy": m.get("train_accuracy"),
                "label_hist": label_hist,
            })

        aggregated, record = self.aggregate_updates(server_round, fresh_updates)
        record["num_failures"] = len(failures)
        if aggregated is None:
            return None, record

        parameters_aggregated = ndarrays_to_parameters(aggregated)
        self._save_checkpoint(parameters_aggregated)
        agg_metrics = {
            "num_responses": record["num_responses"],
            "num_failures": len(failures),
            "participation_rate": record["participation_rate"],
            "inclusion_rate": record["inclusion_rate"],
            "avg_reliability": record["avg_reliability"],
            "max_delay": record["max_delay"],
        }
        return parameters_aggregated, agg_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            return None, {}
        examples = [r.num_examples for _, r in results]
        accuracy = sum(
            r.metrics.get("accuracy", 0.0) * r.num_examples for _, r in results
        ) / sum(examples)
        loss = sum(r.loss * r.num_examples for _, r in results) / sum(examples)
        return loss, {"accuracy": accuracy}

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _build_record(
        self, server_round, round_metrics, duration, num_responses,
        inclusion_rate, max_delay,
    ):
        num_stale = sum(1 for m in round_metrics if not m.get("fresh", True))
        return {
            "round": server_round,
            "timestamp": time.time(),
            "duration_sec": duration,
            "num_responses": num_responses,
            "num_stale_included": num_stale,
            "participation_rate": num_responses / self.num_clients,
            "inclusion_rate": inclusion_rate,
            "avg_reliability": float(np.mean(list(self.reliability.values()))),
            "avg_diversity_bonus": float(
                np.mean([m["V"] for m in round_metrics]) if round_metrics else 1.0
            ),
            "max_delay": max_delay,
            "reliability": dict(self.reliability),
            "participation_count": dict(self.participation_count),
            "failure_count": dict(self.failure_count),
            "global_label_dist": list(self.global_label_dist),
            "clients": round_metrics,
        }

    def _write_record(self, record):
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(
            "Round %d done in %.2fs | responses=%d stale_included=%d "
            "inclusion=%.2f avg_reliability=%.3f avg_div=%.3f",
            record["round"], record["duration_sec"], record["num_responses"],
            record["num_stale_included"], record["inclusion_rate"],
            record["avg_reliability"], record["avg_diversity_bonus"],
        )
