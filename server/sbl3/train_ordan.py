"""
Train DQN, Double DQN, or PPO with a hex CNN on an Atlatl scenario (default: ordan-basin).

  uv run --directory server python sbl3/train_ordan.py --algo ppo --steps 500000
  uv run --directory server python sbl3/train_ordan.py --algo ddqn --steps 1000000 --obs gym14 --actions 19

Every run writes to models/<scenario>/<run_name>/:
  config.json                 every setting used, plus host / GPU / timing
  monitor/env<k>.monitor.csv  one row per TRAINING episode: r (reward = final score), l (length), t (seconds), score
  eval.csv                    one row per EVALUATION: timesteps, wall_s, mean, std, min, max, mean_len, n
  tb/                         tensorboard logs (loss, exploration rate, eval/mean_reward, ...)
  best_model.zip              best eval mean so far
  model_<N>k.zip              snapshots at the --save-at step counts
  final_model.zip             model at the end of training
  wandb/                      only with --wandb-project: live mirror of everything in tb/ on wandb.ai

Design notes
- Reward is RawRewArt: per-step change in game score, so episode reward == final game score.
- --shaping potential trains on a shaped, rescaled reward instead (PotentialShaping below):
      reward = (score change + gamma * V(next) - V(now)) / --reward-scale
      V = --shape-city * city lead + --shape-strength * strength lead   (own side minus enemy)
          - --shape-dist * sum of own units' distances to the nearest city not yet held (0 on a held city)
  Potential-based shaping (Ng, Harada & Russell 1999) leaves the optimal policy unchanged; it credits a
  captured city or a won exchange at the step it happens. Only the training envs are shaped: monitor
  files and evaluations still record the raw game score, so runs stay comparable with unshaped ones.
- Training envs always run in subprocesses (SubprocVecEnv). The Atlatl server keeps module-level
  globals, so only ONE environment can live in a process. Subprocesses give each env its own copy
  and leave the main process free to hold the evaluation env.
- Double DQN is SB3's DQN with one change: the next action is chosen by the online network and
  evaluated by the target network (van Hasselt et al., 2016). SB3's DQN uses the target network for both.
- DQN and Double DQN log the gradient norm before clipping (train/grad_norm, grad_norm_max, clip_frac)
  and the mean Q-value (train/q_mean).
- --wake-steps N switches DQN / Double DQN to a wake/sleep schedule: play N steps with the network frozen
  (wake), then N/4 gradient steps with no play against a frozen target net, then copy online -> target (sleep).
  Same updates per transition and same target-update rate as the default when N = --target-update.
"""
import argparse
import csv
import json
import os
import platform
import random
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import numpy as np
import torch as th
import torch.nn.functional as F
from torch import nn
import gymnasium as gym
import hexagdly
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.dqn.policies import CnnPolicy as DQNCnnPolicy

OBS_CHANNELS = {"gym": 3, "gym12": 12, "gym13": 13, "gym14": 14, "gym16": 16, "gym18": 18}


# ----------------------------------------------------------------------------- network
class HexBlock(nn.Module):
    def __init__(self, in_ch, out_ch, residual):
        super().__init__()
        self.conv = hexagdly.Conv2d(in_ch, out_ch, kernel_size=1, stride=1)
        self.residual = residual and in_ch == out_ch

    def forward(self, x):
        y = self.conv(x)
        if self.residual:
            y = y + x
        return F.relu(y)


class HexCNN(BaseFeaturesExtractor):
    """Stack of hex convolutions (each sees the 6 neighbours), then flatten and a linear layer.
    Same shape as the repo's MyCNN, with width, depth, and residuals configurable."""

    def __init__(self, observation_space: gym.spaces.Box, features_dim=512, conv_channels=64,
                 conv_layers=7, residual=False):
        super().__init__(observation_space, features_dim)
        in_ch = observation_space.shape[0]
        layers = OrderedDict(conv0=HexBlock(in_ch, conv_channels, residual=False))
        for i in range(conv_layers):
            layers[f"conv{i + 1}"] = HexBlock(conv_channels, conv_channels, residual)
        layers["flatten"] = nn.Flatten()
        self.cnn = nn.Sequential(layers)
        with th.no_grad():
            n_flat = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs.float()))


class HexTransformer(BaseFeaturesExtractor):
    """Transformer over hexes: every hex is one token (its observation channels + a learned position
    embedding), so self-attention lets each hex see the whole map in one layer, where the CNN needs a
    stack of neighbour-only convolutions. Ends like HexCNN (each hex projected to 64 features, flatten,
    linear layer) so the Q-head still sees which hex holds what, with the same size of final layer."""

    def __init__(self, observation_space: gym.spaces.Box, features_dim=512, d_model=128, n_layers=4, n_heads=4,
                 out_per_hex=64):
        super().__init__(observation_space, features_dim)
        c, h, w = observation_space.shape
        self.embed = nn.Linear(c, d_model)
        self.pos = nn.Parameter(th.randn(1, h * w, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.per_hex = nn.Linear(d_model, out_per_hex)
        self.linear = nn.Sequential(nn.Flatten(), nn.Linear(h * w * out_per_hex, features_dim), nn.ReLU())

    def forward(self, obs):
        x = obs.float().flatten(2).transpose(1, 2)   # (batch, channels, H, W) -> (batch, hexes, channels)
        return self.linear(self.per_hex(self.norm(self.encoder(self.embed(x) + self.pos))))


# ----------------------------------------------------------------------------- DQN / Double DQN
class LoggedDQN(DQN):
    """SB3 DQN.train(), plus gradient-norm logging and an optional wake/sleep schedule.

    Logged per dump window (averaged over every gradient step since the last log write):
      train/grad_norm       gradient norm BEFORE clipping
      train/grad_norm_max   largest pre-clip norm in the window
      train/clip_frac       fraction of gradient steps where the norm exceeded max_grad_norm (SB3: 10)
      train/q_mean          mean Q-value of the sampled actions (drifting upward = divergence)

    Wake/sleep (sync_target_after_train=True): train() is called once per wake phase and its
    gradient steps form the sleep phase. The target network is frozen for the whole sleep and
    copied from the online network at the end of it, instead of every target_update_interval steps.
    """
    double = False
    sync_target_after_train = False
    # Action masking (--mask-actions): > 0 means the observation's last channel holds the legal-action mask
    # (ActionMaskObs). Set on the instance, so it is saved with the model and restored by load().
    action_mask_n = 0
    # Imitation (--imitate): expert (pass-agg) observations / actions kept on the device for a large-margin
    # loss (DQfD, Hester et al. 2018) added to every TD update. Not saved with the model.
    expert_obs = None
    expert_act = None
    imitate_weight = 0.0
    imitate_margin = 10.0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["expert_obs", "expert_act"]

    def _margin_loss(self, batch_size):
        """max_a [Q(s,a) + margin * (a != a_E)] - Q(s,a_E) over legal actions, on an expert minibatch.
        Zero once the expert's action beats every other legal action by the margin. Returns (loss, accuracy)."""
        idx = th.randint(0, self.expert_obs.shape[0], (batch_size,), device=self.expert_obs.device)
        obs, act = self.expert_obs[idx], self.expert_act[idx]
        q = self.q_net(obs)
        margins = th.full_like(q, self.imitate_margin).scatter_(1, act, 0.0)
        q_e = q.gather(1, act).squeeze(1)
        loss = (self._masked(q + margins, obs).max(dim=1)[0] - q_e).mean()
        acc = (self._masked(q, obs).argmax(dim=1) == act.squeeze(1)).float().mean()
        return loss, acc.item()

    def _td_loss(self, replay_data):
        discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
        with th.no_grad():
            next_obs = replay_data.next_observations
            if self.double:
                # Online network picks the next action, target network scores it.
                # (masked: the next action is chosen among legal actions only)
                next_actions = self._masked(self.q_net(next_obs), next_obs).argmax(dim=1, keepdim=True)
                next_q_values = th.gather(self.q_net_target(next_obs), 1, next_actions)
            else:
                next_q_values = self._masked(self.q_net_target(next_obs), next_obs).max(dim=1, keepdim=True)[0]
            target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
        current_q_values = th.gather(self.q_net(replay_data.observations), 1, replay_data.actions.long())
        return F.smooth_l1_loss(current_q_values, target_q_values), current_q_values

    def _legal(self, obs):
        """(batch, n_actions) legal-action mask decoded from the observation's last channel."""
        flat = obs[:, -1].reshape(obs.shape[0], -1)[:, :self.action_mask_n]
        return flat > 0.5

    def _masked(self, q, obs):
        return q.masked_fill(~self._legal(obs), -1e9) if self.action_mask_n else q

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        """With masking: greedy over legal actions, and epsilon-exploration samples a legal action."""
        if not self.action_mask_n:
            return super().predict(observation, state, episode_start, deterministic)
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.ndim == len(self.observation_space.shape)
        batch = obs[None] if single else obs
        legal = self._legal(batch)
        with th.no_grad():
            q = self.q_net(th.as_tensor(batch, device=self.device)).cpu().numpy()
        q[~legal] = -np.inf
        actions = q.argmax(axis=1)
        if not deterministic:
            for i in np.flatnonzero(np.random.rand(len(batch)) < self.exploration_rate):
                actions[i] = np.random.choice(np.flatnonzero(legal[i]))
        return (actions[0] if single else actions), state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        """The random warm-up before learning_starts also samples only legal actions."""
        if not self.action_mask_n or self.num_timesteps >= learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        legal = self._legal(np.asarray(self._last_obs))
        action = np.array([np.random.choice(np.flatnonzero(m)) for m in legal])
        return action, action

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        if "train/grad_norm" not in self.logger.name_to_value:   # window was just written out
            self._grad_norm_max = 0.0
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            loss, current_q_values = self._td_loss(replay_data)
            losses.append(loss.item())
            if self.expert_obs is not None and self.imitate_weight:
                m_loss, acc = self._margin_loss(batch_size)
                loss = loss + self.imitate_weight * m_loss
                self.logger.record_mean("train/margin_loss", m_loss.item())
                self.logger.record_mean("train/expert_acc", acc)
            self.policy.optimizer.zero_grad()
            loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm).item()
            self.policy.optimizer.step()
            self.logger.record_mean("train/grad_norm", grad_norm)
            self.logger.record_mean("train/clip_frac", float(grad_norm > self.max_grad_norm))
            self.logger.record_mean("train/q_mean", current_q_values.mean().item())
            self._grad_norm_max = max(self._grad_norm_max, grad_norm)
        self._n_updates += gradient_steps
        if self.sync_target_after_train:
            self.q_net_target.load_state_dict(self.q_net.state_dict())
        self.logger.record("train/grad_norm_max", self._grad_norm_max)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class DoubleDQN(LoggedDQN):
    """Double DQN (van Hasselt et al., 2016): only the next-action choice in train() differs."""
    double = True


# ----------------------------------------------------------------------------- environment
class PotentialShaping(gym.Wrapper):
    """reward = (r + gamma * V(s') - V(s)) / scale, with V(s') = 0 at the end of the game.
    V(s) = w_city * (own cities - enemy cities) + w_strength * (own - enemy total strength of effective units),
    read from the game AI's board after each step (the step that ends a turn includes the opponent's reply).
    gamma must be the agent's discount for the optimal policy to stay unchanged."""

    def __init__(self, env, role, gamma, w_city, w_strength, scale, w_dist=0.0, w_capture=0.0):
        super().__init__(env)
        self.own, self.opp = role, ("red" if role == "blue" else "blue")
        self.gamma, self.w_city, self.w_strength, self.scale = gamma, w_city, w_strength, scale
        self.w_dist = w_dist
        self.w_capture = w_capture
        self.max_dist = None

    def city_distance(self, ai):
        """Sum over own units of the distance (hex widths) to the nearest city the side does not hold yet.
        A unit standing on a city its side holds counts 0 (holding it); a destroyed / ineffective unit counts
        the map diameter, so losing a unit never raises V. If the side holds every city, distance to any city."""
        import map as hexmap
        owners = getattr(ai, "city_owners", None) or {}
        hexes = [ai.mapData.hexIndex[c] for c in owners]
        targets = [ai.mapData.hexIndex[c] for c, o in owners.items() if o != self.own] or hexes
        if self.max_dist is None:
            xs = [h.x_grid for h in ai.mapData.hexIndex.values()]
            ys = [h.y_grid for h in ai.mapData.hexIndex.values()]
            self.max_dist = hexmap.gridDistance(min(xs), min(ys), max(xs), max(ys))
        total = 0.0
        for u in ai.unitData.units():
            if u.faction != self.own:
                continue
            if u.ineffective or not u.hex:
                total += self.max_dist
            elif owners.get(u.hex.id) == self.own:
                continue
            else:
                total += min((hexmap.gridDistance(u.hex.x_grid, u.hex.y_grid, t.x_grid, t.y_grid) for t in targets),
                             default=0.0)
        return total

    def pending_captures(self, ai):
        """City credit paid on the capturing move (the presentation's fix 1, done score-preserving):
        cities an own unit stands on that the side does not own yet. Ownership only flips at the end of the
        phase, so this counts the city swing the phase end is about to pay: 1 for a neutral city
        (0 -> +1 city), 2 for an enemy city (-1 -> +1). Once the phase ends the city is owned and the term
        drops back to 0, so the credit paid on the move is taken back on the step that ends the turn."""
        owners = getattr(ai, "city_owners", None) or {}
        n = 0.0
        for u in ai.unitData.units():
            if u.faction != self.own or u.ineffective or u.hex is None or u.hex.id not in owners:
                continue
            o = owners[u.hex.id]
            n += 0.0 if o == self.own else (2.0 if o == self.opp else 1.0)
        return n

    def potential(self):
        import server
        ai = server.getGymAI()
        owners = list((getattr(ai, "city_owners", None) or {}).values())
        city_lead = owners.count(self.own) - owners.count(self.opp)
        strength_lead = sum(u.currentStrength * (1 if u.faction == self.own else -1)
                            for u in ai.unitData.units() if not u.ineffective)
        v = self.w_city * city_lead + self.w_strength * strength_lead
        if self.w_dist:
            v -= self.w_dist * self.city_distance(ai)
        if self.w_capture:
            v += self.w_capture * self.pending_captures(ai)
        return v

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.v = self.potential()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        v_next = 0.0 if terminated else self.potential()
        shaped = (reward + self.gamma * v_next - self.v) / self.scale
        self.v = v_next
        return obs, shaped, terminated, truncated, info


class CoveragePotential:
    """Movement-cost city-coverage potential of the Lydian reward paper (sec. 6.1, eqs. 6.1-6.5), for Ordan.
      d_i(c)  = cheapest terrain route of unit i to city c, in activations (sum of entry costs / 100,
                mobility.cost of the unit's type; occupancy ignored, so it is a static per-map table)
      C_c     = 1 - exp(-(1/kappa) * sum_own h_i exp(-d_i(c)/tau))     own coverage, saturates
      T_c     = sum_enemy h_j exp(-d_j(c)/tau)                           enemy pressure
      w_c     = 10 * (1 + mu_t * T_c + mu_z * [c not held by own side])  10 = city points per phase
      Phi     = eta * sum_c w_c * C_c         (in score points; built from the learner's own side)
    h = surviving strength fraction; destroyed / ineffective units contribute nothing."""

    def __init__(self, role, eta=4.0, kappa=1.0, tau=1.0, mu_t=0.5, mu_z=1.0):
        self.own, self.opp = role, ("red" if role == "blue" else "blue")
        self.eta, self.kappa, self.tau, self.mu_t, self.mu_z = eta, kappa, tau, mu_t, mu_z
        self.table = None   # (unit type, hex id) -> np.array of activations to each city
        self.cities = None

    def _build(self, ai):
        import heapq, mobility
        import map as hexmap
        md = ai.mapData
        self.cities = list((getattr(ai, "city_owners", None) or {}).keys())
        types = {u.type for u in ai.unitData.units()}
        self.table = {}
        for t in types:
            cost = mobility.cost[t]
            per_city = []
            for cid in self.cities:
                # reverse Dijkstra: D(v) = cost of going from v to the city; stepping v -> w costs cost(w)
                dist = {cid: 0.0}
                pq = [(0.0, cid)]
                while pq:
                    dv, vid = heapq.heappop(pq)
                    if dv > dist.get(vid, np.inf):
                        continue
                    v = md.hexIndex[vid]
                    step = cost[v.terrain]
                    if step == np.inf:
                        continue
                    for u in hexmap.getNeighborHexes(v, md):
                        nd = dv + step / 100.0
                        if nd < dist.get(u.id, np.inf):
                            dist[u.id] = nd
                            heapq.heappush(pq, (nd, u.id))
                per_city.append(dist)
            for hid in md.hexIndex:
                self.table[(t, hid)] = np.array([d.get(hid, np.inf) for d in per_city])

    def terms(self, ai):
        if self.table is None:
            self._build(ai)
        k = len(self.cities)
        own_sum, threat = np.zeros(k), np.zeros(k)
        for u in ai.unitData.units():
            if u.ineffective or u.hex is None:
                continue
            e = (u.currentStrength / 100.0) * np.exp(-self.table[(u.type, u.hex.id)] / self.tau)
            if u.faction == self.own:
                own_sum += e
            elif u.faction == self.opp:
                threat += e
        cover = 1.0 - np.exp(-own_sum / self.kappa)
        owners = getattr(ai, "city_owners", None) or {}
        not_held = np.array([owners.get(c) != self.own for c in self.cities], dtype=float)
        w = 10.0 * (1.0 + self.mu_t * threat + self.mu_z * not_held)
        return cover, threat, w

    def __call__(self, ai):
        cover, _, w = self.terms(ai)
        return self.eta * float((w * cover).sum())


class PaperReward(gym.Wrapper):
    """Ordan version of the paper's score-preserving reward (secs. 5.1, 5.3, 5.5):
        r_t = sign * dS_t / c  +  beta_t * Phi(x_t+1) / c  -  Phi(x_t) / c,     Phi(terminal) = 0
        beta_t = gamma_ph ** (player phases completed during step t)            (phase clock, eq. 5.6)
    dS = raw score change of the step (RawRewArt underneath already applies the sign), c = 140 = city income
    of one full turn with all 7 cities. beta_t goes to the learner as info['discount'] (PhaseDiscountBuffer),
    so every decision inside a phase discounts the phase-end reward equally (beta = 1 within a phase).
    With gamma_ph = 1 the undiscounted return is final score / c - Phi(x0) / c on every game."""

    def __init__(self, env, role, gamma_ph=0.995, c=140.0, **potential_kwargs):
        super().__init__(env)
        self.gamma_ph, self.c = gamma_ph, c
        self.phi = CoveragePotential(role, **potential_kwargs)
        self.v = 0.0

    def _phase(self):
        import server
        return server.getGymAI().phaseCount

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        import server
        self.v = self.phi(server.getGymAI())
        self.p = self._phase()
        return obs, info

    def step(self, action):
        import server
        obs, reward, terminated, truncated, info = self.env.step(action)
        p = self._phase()
        beta = self.gamma_ph ** max(p - self.p, 0)
        self.p = p
        v_next = 0.0 if terminated else self.phi(server.getGymAI())
        shaped = (reward + beta * v_next - self.v) / self.c
        self.v = v_next
        info = dict(info, discount=beta, raw_reward=reward)
        return obs, shaped, terminated, truncated, info


class TurnInfoObs(gym.ObservationWrapper):
    """Interface fix of the paper (sec. 6.2): two extra channels for the critic.
      acted     1 at own units already asked to act this phase (AI18's canMove stays 1 after a wait)
      remaining phases left / maxPhases, constant over the map (AI18 only has 0.9**phase)"""

    def __init__(self, env):
        super().__init__(env)
        c, h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (c + 2, h, w), np.float32)

    def observation(self, obs):
        import server
        ai = server.getGymAI()
        acted = np.zeros(obs.shape[1:], dtype=np.float32)
        for u in ai.unitData.units():
            if u.faction == ai.role and u.hex is not None and ai.attempted_moveD.get(u.uniqueId):
                acted[u.hex.y_offset, u.hex.x_offset] = 1.0
        rem = np.full(obs.shape[1:], max(ai.maxPhases - ai.phaseCount, 0) / ai.maxPhases, dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32), acted[None], rem[None]], axis=0)


from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples


class PhaseDiscountBuffer(ReplayBuffer):
    """Replay buffer that stores a per-transition discount from info['discount'] (PaperReward) and returns it
    as ReplayBufferSamples.discounts, which LoggedDQN._td_loss uses in place of gamma."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discounts = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.discounts[self.pos] = np.array([info.get("discount", 1.0) for info in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        # same env index draw as the parent: draw it here and reuse it
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            (self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self.discounts[batch_inds, env_indices].reshape(-1, 1),
        )
        return ReplayBufferSamples(*tuple(map(self.to_torch, data)))


def legal_actions(n):
    """Hex action spaces: which of the n actions are legal for the unit about to move.
    Action 0 (wait) always is; action a > 0 is legal if its target hex is a move target or holds an enemy
    in range. Anything else is what gym_ai_surrogate silently turns into a wait. Returns (mask, mover)."""
    import server
    ai = server.getGymAI()
    legal = np.zeros(n, dtype=bool)
    legal[0] = True
    mover = ai.nextMover()
    if mover is None or mover.hex is None:
        return legal, mover
    moves = mover.findMoveTargets(ai.mapData, ai.unitData)
    fire_hexes = [f.hex for f in mover.findFireTargets(ai.unitData)]
    hex = mover.hex
    offsets = ai.oddXOffsets18 if hex.x_offset % 2 else ai.evenXOffsets18
    for a in range(1, n):
        d = offsets[a - 1]
        h = ai.mapData.hexIndex.get(f"hex-{hex.x_offset + d[0]}-{hex.y_offset + d[1]}")
        legal[a] = h is not None and (h in moves or h in fire_hexes)
    return legal, mover


def expert_action(n, attack=None):
    """pass-agg's choice for the unit about to move, restricted to the n hex actions (imitation target).
    Posture for the whole side from the strength comparison (pass_agg.getPosture); fire at a random enemy
    if one is reachable by an action; else the move action with the best pass-agg hex score, if it beats
    staying put; else wait (0). Mirrors gym_ai_surrogate: a hex that is a move target is a move."""
    import server
    import map as hexmap
    ai = server.getGymAI()
    legal, mover = legal_actions(n)
    if mover is None or mover.hex is None:
        return 0
    own, opp = ai.role, ("red" if ai.role == "blue" else "blue")
    strength = {own: 0, opp: 0}
    for u in ai.unitData.units():
        if not u.ineffective and u.faction in strength:
            strength[u.faction] += u.currentStrength
    if attack is None:   # pass-agg: one posture for the side; a teacher model passes its own per-unit choice
        attack = strength[own] >= strength[opp]
    moves = mover.findMoveTargets(ai.mapData, ai.unitData)
    hex = mover.hex
    offsets = ai.oddXOffsets18 if hex.x_offset % 2 else ai.evenXOffsets18
    move_acts, fire_acts = [], []
    for a in range(1, n):
        if not legal[a]:
            continue
        d = offsets[a - 1]
        h = ai.mapData.hexIndex[f"hex-{hex.x_offset + d[0]}-{hex.y_offset + d[1]}"]
        (move_acts if h in moves else fire_acts).append((a, h))
    if fire_acts:
        return random.choice(fire_acts)[0]
    enemies = [u.hex for u in ai.unitData.units() if u.faction == opp and not u.ineffective and u.hex]
    cities = [ai.mapData.hexIndex[c] for c in (getattr(ai, "city_owners", None) or {})]

    def score(h):
        dist = lambda hs: min((hexmap.gridDistance(h.x_grid, h.y_grid, t.x_grid, t.y_grid) for t in hs),
                              default=float("inf"))
        s = dist(enemies) if attack else float("inf")
        d_city = dist(cities)
        if d_city < float("inf"):
            s = d_city if s == float("inf") else s + d_city
        return s
    if move_acts:
        a, h = min(move_acts, key=lambda ah: score(ah[1]))
        if score(h) < score(hex):
            return a
    return 0


def teacher_posture(teacher):
    """The posture a per-unit posture model (ai/multigym_unit_ai.py) picks for the unit about to move:
    True = agg, False = pass, None = no unit to move. Builds that model's 18-channel observation from this
    env's live board (same channels, same unit order) and takes its greedy choice."""
    import server
    import observation
    ai = server.getGymAI()
    mover = ai.nextMover()
    if mover is None or mover.hex is None:
        return None
    mdat, udat, owners = ai.mapData, ai.unitData, (getattr(ai, "city_owners", None) or {})
    phase = 1.0 - 0.9 ** ai.phaseCount
    score = ai.last_score / 1000.0
    f = observation.feature
    mover_id = mover.uniqueId
    obs = np.stack([
        f(observation.canMoveFeature, "unit", mdat, udat),
        f(observation.blueUnitFeature, "unit", mdat, udat),
        f(observation.redUnitFeature, "unit", mdat, udat),
        f(observation.unitTypeFeatureFactory("infantry"), "unit", mdat, udat),
        f(observation.unitTypeFeatureFactory("mechinf"), "unit", mdat, udat),
        f(observation.unitTypeFeatureFactory("armor"), "unit", mdat, udat),
        f(observation.unitTypeFeatureFactory("artillery"), "unit", mdat, udat),
        f(observation.terrainFeatureFactory("clear"), "hex", mdat, udat),
        f(observation.terrainFeatureFactory("water"), "hex", mdat, udat),
        f(observation.terrainFeatureFactory("rough"), "hex", mdat, udat),
        f(observation.terrainFeatureFactory("urban"), "hex", mdat, udat),
        f(observation.terrainFeatureFactory("marsh"), "hex", mdat, udat),
        f(observation.terrainFeatureFactory("unused"), "hex", mdat, udat),
        f(observation.cityOwnerFeatureFactory("blue"), "owner", mdat, udat, owners),
        f(observation.cityOwnerFeatureFactory("red"), "owner", mdat, udat, owners),
        f(observation.constantFeatureFactory(phase), "hex", mdat, udat),
        f(observation.constantFeatureFactory(score), "hex", mdat, udat),
        f(lambda u: 1.0 if u.uniqueId == mover_id else 0.0, "unit", mdat, udat),
    ]).astype(np.float32)
    posture, _ = teacher.predict(obs, deterministic=True)
    return bool(int(posture))


def teacher_action(n, teacher):
    """The per-unit model's posture for the unit about to move (teacher_posture), carried out as a hex action."""
    attack = teacher_posture(teacher)
    return 0 if attack is None else expert_action(n, attack=attack)


class ActionMaskObs(gym.ObservationWrapper):
    """Hex action spaces (--mask-actions): append one channel holding the legal-action mask of the unit about
    to move, in its first n cells (row-major). LoggedDQN reads it back to act, explore and bootstrap over
    legal actions only, so the replay buffer stores each state's mask with it."""

    def __init__(self, env):
        super().__init__(env)
        self.n = int(env.action_space.n)
        c, h, w = env.observation_space.shape
        assert h * w >= self.n, "map too small to hold the action mask"
        self.observation_space = gym.spaces.Box(0.0, 1.0, (c + 1, h, w), np.float32)

    teacher = None

    def expert_action(self):
        """Called through SubprocVecEnv.env_method during --imitate data collection."""
        if self.teacher is not None:
            return teacher_action(self.n, self.teacher)
        return expert_action(self.n)

    def set_teacher(self, path):
        """--imitate-teacher: load a per-unit posture model (multigym-unit) in this worker; expert_action then
        plays that model's pass / agg choice for each unit instead of pass-agg's side-wide posture."""
        self.teacher = DoubleDQN.load(path, device="cpu")
        return True

    def observation(self, obs):
        ch = np.zeros(obs.shape[1:], dtype=np.float32)
        ch.flat[:self.n] = legal_actions(self.n)[0]
        return np.concatenate([np.asarray(obs, dtype=np.float32), ch[None]], axis=0)


class IdlePenalty(gym.Wrapper):
    """Hex action spaces only: subtract `penalty` score points whenever the unit to move had a legal move or
    shot but the action was wait (0), off-map, or illegal (all of which leave the unit sitting there).
    A unit standing on a city hex is never penalized (holding the city)."""

    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def idle(self, action):
        import server
        ai = server.getGymAI()
        legal, mover = legal_actions(int(self.env.action_space.n))
        if mover is None or mover.hex is None or mover.hex.id in (getattr(ai, "city_owners", None) or {}):
            return False                    # holding a city is never idle
        if not legal[1:].any():
            return False                    # forced wait
        return action == 0 or not legal[action]

    def step(self, action):
        idle = self.idle(int(action))
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward - self.penalty * idle, terminated, truncated, info


def make_env(scenario, obs, actions19, opponent, seed, monitor_path, behaviors=None, role="blue", shaping=None,
             idle_penalty=0.0, unit_postures=False, mask=False, turn_info=False, paper=None, opp_model=None,
             default_reward=False):
    """Factory run inside a worker process. Builds one Atlatl gym env with raw-score reward.

    default_reward=True -> keep Atlatl's stock reward (BoronRewArt: negatives set to 0, +25 at game end, scaled
                        by surviving strength) instead of the raw score change. For the before/after comparison.
                        The stock reward has no sign flip, so for Red the score change is negated first and the
                        same rule applied (otherwise Red would be paid for Blue's gains). info['score'] stays
                        the game score.

    opponent="unit-rl" + opp_model=<zip> -> the other side is played by that per-unit posture RL model
                        (ai/unit_rl_opponent.py) instead of a script.

    behaviors=None   -> hex-level env (gym_interface): each action is a move/fire target hex.
    behaviors=[...]  -> behavior env (multigym): each action picks which scripted agent from the
                        registry (e.g. "pass", "agg") makes the current unit's move. Uses its own
                        fixed 17-channel observation, so `obs` and `actions19` are ignored.
    shaping=dict(gamma, w_city, w_strength, scale) -> wrap in PotentialShaping, outside the Monitor
                        (the monitor keeps logging the raw game score).
    unit_postures=True -> behavior env where each action is pass/agg for one named unit, on the live board
                        (ai/multigym_unit_ai.py; 18 channels). Needs behaviors == ["pass", "agg"].
    mask=True        -> hex env with the legal-action mask appended as a last channel (ActionMaskObs).
    turn_info=True   -> hex env with 'already acted' and 'phases left' channels (TurnInfoObs), before the mask.
    paper=dict(...)  -> PaperReward (score/140 + coverage potential, phase-clock discount in info['discount']).
    """
    def _init():
        os.chdir(SERVER_DIR)
        if str(SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(SERVER_DIR))
        import server
        from ai.gym_ai_surrogate import RawRewArt
        th.set_num_threads(1)       # workers only simulate the game
        random.seed(seed)           # the scripted opponent's only randomness is python's random
        np.random.seed(seed)
        if opponent == "unit-rl":
            import airegistry   # first: imports the ai modules in an order that avoids a circular import
            import ai.unit_rl_opponent as unit_opp
            unit_opp.AI.model = DoubleDQN.load(opp_model, device="cpu")
        if behaviors:
            import multigym
            env = multigym.GymEnvironment(role=role, subAIs=list(behaviors), versusAI=opponent,
                                          scenario=scenario, actions19=False, saveReplay=False, verbose=False,
                                          gymAI="multigym-unit" if unit_postures else "multigym")
        else:
            import gym_interface
            env = gym_interface.GymEnvironment(role=role, versusAI=opponent, scenario=scenario,
                                               ai=obs, actions19=actions19, saveReplay=False, verbose=False)
        if not default_reward:
            server.getGymAI().rewart_class = RawRewArt   # takes effect at every reset()
        elif role == "red":
            from ai.gym_ai_surrogate import BoronRewArt

            class BoronRewArtRed(BoronRewArt):   # the stock rule on Red's own score change
                def engineeredReward(self, raw_reward, unitData, is_terminal=False):
                    return super().engineeredReward(-raw_reward, unitData, is_terminal)
            server.getGymAI().rewart_class = BoronRewArtRed
        env = Monitor(env, filename=monitor_path, info_keywords=("score",))
        if turn_info and not behaviors:
            env = TurnInfoObs(env)
        if mask and not behaviors:
            env = ActionMaskObs(env)
        if idle_penalty and not behaviors:
            env = IdlePenalty(env, idle_penalty)
        if shaping:
            env = PotentialShaping(env, role, **shaping)
        if paper:
            env = PaperReward(env, role, **paper)
        return env
    return _init


# ----------------------------------------------------------------------------- logging
class CsvEvalCallback(BaseCallback):
    """Evaluate every `every` env steps (total across envs), append a row to eval.csv, keep the best model."""

    def __init__(self, eval_env, every, n_episodes, out_dir, save_at=()):
        super().__init__()
        self.eval_env, self.every, self.n_episodes = eval_env, every, n_episodes
        self.out_dir = Path(out_dir)
        self.save_at = sorted(save_at)   # step counts at which to keep a model snapshot
        self.next_at = every
        self.last_eval_at = -1
        self.best = -np.inf
        self.t0 = time.time()
        self.csv_path = self.out_dir / "eval.csv"
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "wall_s", "mean", "std", "min", "max", "mean_len", "n"])

    def _evaluate(self):
        self.last_eval_at = self.num_timesteps
        rewards, lengths = evaluate_policy(self.model, self.eval_env, n_eval_episodes=self.n_episodes,
                                           deterministic=True, return_episode_rewards=True)
        row = [self.num_timesteps, round(time.time() - self.t0, 1), float(np.mean(rewards)),
               float(np.std(rewards)), float(np.min(rewards)), float(np.max(rewards)),
               float(np.mean(lengths)), len(rewards)]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        self.logger.record("eval/mean_reward", row[2])
        self.logger.record("eval/std_reward", row[3])
        self.logger.record("eval/min_reward", row[4])
        self.logger.record("eval/max_reward", row[5])
        self.logger.record("eval/mean_ep_length", row[6])
        if row[2] > self.best:
            self.best = row[2]
            self.model.save(self.out_dir / "best_model")
        self.logger.record("eval/best_mean_reward", self.best)
        self.logger.dump(self.num_timesteps)   # write now, at this step (also what wandb picks up)
        print(f"[eval] t={self.num_timesteps:>9,}  mean={row[2]:9.1f}  std={row[3]:8.1f}  "
              f"best={self.best:9.1f}  wall={row[1]:8.0f}s", flush=True)

    def _on_step(self):
        while self.save_at and self.num_timesteps >= self.save_at[0]:
            k = self.save_at.pop(0)
            self.model.save(self.out_dir / f"model_{k // 1000}k")
            print(f"[snapshot] saved model_{k // 1000}k at t={self.num_timesteps:,}", flush=True)
        if self.num_timesteps >= self.next_at:
            while self.next_at <= self.num_timesteps:
                self.next_at += self.every
            self._evaluate()
        return True

    def _on_training_end(self):
        # Final eval, unless a scheduled one just ran (within one collection of steps).
        if self.num_timesteps - self.last_eval_at > self.every // 10:
            self._evaluate()


# ----------------------------------------------------------------------------- main
def collect_expert(model, env, n_steps):
    """Play pass-agg's choices (expert_action) through the training envs for n_steps transitions. Each one goes
    into the replay buffer; observations and actions are also returned for the margin loss."""
    obs = env.reset()
    obs_l, act_l, scores = [], [], []
    while len(act_l) * env.num_envs < n_steps:
        acts = np.array(env.env_method("expert_action"), dtype=np.int64)
        new_obs, rewards, dones, infos = env.step(acts)
        next_obs = new_obs.copy()
        for i, d in enumerate(dones):
            if d:
                next_obs[i] = infos[i]["terminal_observation"]
                if "episode" in infos[i]:
                    scores.append(infos[i]["episode"]["r"])
        model.replay_buffer.add(obs, next_obs, acts, rewards, dones, infos)
        obs_l.append(obs)
        act_l.append(acts)
        obs = new_obs
    return np.concatenate(obs_l), np.concatenate(act_l), scores


def pretrain(model, steps, batch_size, sync_every=1000):
    """Supervised start (DQfD pretraining): TD loss on the expert-filled replay buffer + margin loss."""
    model.policy.set_training_mode(True)
    opt = model.policy.optimizer
    for i in range(1, steps + 1):
        td, _ = model._td_loss(model.replay_buffer.sample(batch_size))
        m_loss, acc = model._margin_loss(batch_size)
        loss = td + model.imitate_weight * m_loss
        opt.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
        opt.step()
        if i % sync_every == 0:
            model.q_net_target.load_state_dict(model.q_net.state_dict())
        if i % 2000 == 0 or i == steps:
            print(f"pretrain {i}/{steps}: td {td.item():.3f} margin {m_loss.item():.3f} expert_acc {acc:.3f}",
                  flush=True)
    model.q_net_target.load_state_dict(model.q_net.state_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["dqn", "ddqn", "ppo"], required=True)
    ap.add_argument("--steps", type=int, required=True, help="total training env steps (one step = one unit action)")
    ap.add_argument("--scenario", default="ordan-basin")
    ap.add_argument("--role", default="blue", choices=["blue", "red"],
                    help="side the agent plays. Reward and logged scores are from this side's point of view.")
    ap.add_argument("--opponent", default="pass-agg", help="registry AI that plays the other side")
    ap.add_argument("--obs", default="gym18", choices=sorted(OBS_CHANNELS), help="observation encoder = number of input channels")
    ap.add_argument("--actions", type=int, default=7, choices=[7, 19], help="7 = wait + adjacent hexes; 19 = wait + all hexes within 2")
    ap.add_argument("--behaviors", default=None,
                    help="comma list of registry agents, e.g. 'pass,agg': each action picks which one moves "
                         "the current unit (multigym env). Overrides --obs and --actions.")
    ap.add_argument("--unit-postures", action="store_true",
                    help="with --behaviors pass,agg: each action is pass/agg for one named unit, on the live "
                         "board (ai/multigym_unit_ai.py), instead of letting the script pick the unit")
    ap.add_argument("--mask-actions", action="store_true",
                    help="hex action spaces, dqn/ddqn: only legal actions can be chosen (acting, exploring, targets)")
    ap.add_argument("--arch", default="hexcnn", choices=["hexcnn", "transformer"],
                    help="feature extractor: hex CNN (--conv-*) or transformer over hexes (--tf-*)")
    ap.add_argument("--conv-channels", type=int, default=64)
    ap.add_argument("--conv-layers", type=int, default=7)
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--tf-dim", type=int, default=128, help="transformer token width")
    ap.add_argument("--tf-layers", type=int, default=4)
    ap.add_argument("--tf-heads", type=int, default=4)
    ap.add_argument("--n-envs", type=int, default=8, help="parallel environment processes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--save-at", default="", help="comma list of step counts to keep model snapshots, "
                                                  "e.g. 500000,1000000,1200000 -> model_500k.zip, ...")
    # DQN / DDQN
    ap.add_argument("--buffer-size", type=int, default=200_000, help="replay buffer capacity in transitions (DQN / Double DQN only)")
    ap.add_argument("--no-optimize-memory", action="store_true",
                    help="store next_obs separately (2x replay memory). Default stores each obs once, which is "
                         "exact here because episodes only end by termination, never by time-limit truncation.")
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--exploration-fraction", type=float, default=0.1)
    ap.add_argument("--target-update", type=int, default=10_000)
    ap.add_argument("--wake-steps", type=int, default=0,
                    help="wake/sleep schedule: play this many env steps (total across envs) with the network "
                         "frozen, then train in one block (sleep) and copy online -> target. 0 = SB3's usual "
                         "interleaved training (update every 4 steps, target every --target-update steps).")
    ap.add_argument("--sleep-steps", type=int, default=None,
                    help="gradient steps per sleep; default wake-steps / 4 = same updates per transition as interleaved")
    # PPO
    ap.add_argument("--n-steps", type=int, default=512, help="PPO rollout length per env")
    ap.add_argument("--batch-size", type=int, default=None, help="default: 256 for PPO, 64 for DQN")
    ap.add_argument("--lr", type=float, default=None, help="default: SB3's (3e-4 PPO, 1e-4 DQN)")
    ap.add_argument("--gamma", type=float, default=None,
                    help="discount factor; default SB3's 0.99. Longer games may want 0.995-0.999.")
    # Reward shaping (training envs only; evaluation always reports the raw game score)
    ap.add_argument("--shaping", default="none", choices=["none", "potential"],
                    help="potential: reward = (score change + gamma*V(next) - V(now)) / --reward-scale")
    ap.add_argument("--shape-city", type=float, default=200.0, help="V points per city of lead")
    ap.add_argument("--shape-capture", type=float, default=0.0,
                    help="V points per pending city capture (own unit on a city not yet owned; 2x for an enemy "
                         "city): pays the city on the capturing move, taken back when the phase end pays it")
    ap.add_argument("--paper-reward", action="store_true",
                    help="Lydian-paper reward: score/140 + movement-cost coverage potential, phase-clock discount, "
                         "plus the 'already acted' / 'phases left' observation channels (hex envs)")
    ap.add_argument("--paper-eta", type=float, default=4.0, help="potential scale eta (eq. 6.5)")
    ap.add_argument("--paper-gamma-ph", type=float, default=0.995, help="discount per player phase (eq. 5.6)")
    ap.add_argument("--paper-mu-t", type=float, default=0.5, help="weight of enemy pressure in w_c")
    ap.add_argument("--paper-mu-z", type=float, default=1.0, help="extra weight of cities not held")
    ap.add_argument("--shape-dist", type=float, default=0.0,
                    help="V points lost per hex of own-unit distance to the nearest city not yet held "
                         "(0 on a held city); rewards closing in on cities, never punishes holding one")
    ap.add_argument("--shape-strength", type=float, default=1.5, help="V points per strength point of lead")
    ap.add_argument("--reward-scale", type=float, default=100.0, help="divide the shaped reward by this")
    ap.add_argument("--idle-penalty", type=float, default=0.0,
                    help="hex action spaces: score points lost per wait/illegal action when a legal move or shot existed")
    ap.add_argument("--imitate", type=int, default=0,
                    help="imitation start (needs --mask-actions): collect this many pass-agg transitions, pretrain on "
                         "them, then keep a margin loss toward pass-agg's actions during RL (DQfD)")
    ap.add_argument("--imitate-pretrain", type=int, default=20_000, help="supervised gradient steps before RL")
    ap.add_argument("--imitate-weight", type=float, default=1.0, help="weight of the margin loss during RL")
    ap.add_argument("--imitate-margin", type=float, default=10.0, help="margin in score points")
    ap.add_argument("--imitate-eps", type=float, default=0.1, help="starting exploration rate after pretraining")
    ap.add_argument("--imitate-teacher", type=str, default=None,
                    help="imitate this per-unit posture model (.zip from a --unit-postures run) instead of pass-agg")
    ap.add_argument("--final-eps", type=float, default=0.05, help="exploration rate after the decay (SB3: 0.05)")
    ap.add_argument("--reward", default="raw", choices=["raw", "default"],
                    help="raw = change in game score (RawRewArt, what every run uses); default = Atlatl's stock "
                         "BoronRewArt (sign-flipped first for Red), for the before/after comparison. eval.csv is then in that "
                         "reward's units; game scores are in monitor/*.monitor.csv and the 25-game tests")
    ap.add_argument("--opp-model", type=str, default=None,
                    help="per-unit posture model (.zip) of the OTHER side, used as a training opponent")
    ap.add_argument("--opp-model-envs", type=int, default=0,
                    help="how many of the --n-envs training envs play against --opp-model (the rest: --opponent)")
    ap.add_argument("--out-root", type=Path, default=REPO_DIR / "models")
    ap.add_argument("--run-name", default=None)
    # Weights & Biases (optional). Off unless --wandb-project is given.
    ap.add_argument("--wandb-project", default=None, help="enable wandb logging to this project")
    ap.add_argument("--wandb-entity", default=None, help="wandb user or team (default: your default entity)")
    ap.add_argument("--wandb-group", default=None, help="default: <scenario>_<obs>_a<actions>_c<ch>x<layers>")
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline"],
                    help="offline writes locally; upload later with `wandb sync`")
    args = ap.parse_args()

    # commas or colons (sbatch --export splits on commas, so use pass:agg:field there)
    behaviors = [b.strip() for b in re.split(r"[,:]", args.behaviors) if b.strip()] if args.behaviors else None
    # Short label for the action space, used in run names, plots, and wandb.
    if args.unit_postures and behaviors != ["pass", "agg"]:
        ap.error("--unit-postures needs --behaviors pass,agg (action 0 = pass, 1 = agg)")
    if args.mask_actions and (behaviors or args.algo == "ppo"):
        ap.error("--mask-actions is for the hex action spaces with --algo dqn or ddqn")
    if args.imitate and not args.mask_actions:
        ap.error("--imitate needs --mask-actions (hex action spaces, dqn / ddqn)")
    if args.reward == "default" and (args.shaping != "none" or args.paper_reward):
        ap.error("--reward default: no shaping")
    space_tag = (f"{'unit' if args.unit_postures else 'beh'}-{'-'.join(behaviors)}" if behaviors
                 else f"{args.obs}_a{args.actions}" + ("_mask" if args.mask_actions else ""))
    # PPO has no replay buffer, so only DQN-family run names carry the buffer size.
    buf_tag = f"_b{args.buffer_size // 1000}k" if args.algo in ("dqn", "ddqn") else ""
    if args.wake_steps:
        if args.algo == "ppo":
            ap.error("--wake-steps is for dqn / ddqn (PPO already alternates rollout and training)")
        if args.wake_steps % args.n_envs:
            ap.error(f"--wake-steps must be a multiple of --n-envs ({args.n_envs})")
        args.sleep_steps = args.sleep_steps or args.wake_steps // 4
    ws_tag = f"_ws{args.wake_steps // 1000}k" if args.wake_steps else ""
    shape_tag = ("_pbrs" if args.shaping == "potential" else "") + (
        f"d{args.shape_dist:g}c{args.shape_city:g}s{args.shape_strength:g}"
        if args.shaping == "potential" and args.shape_dist else "") + (
        f"_cap{args.shape_capture:g}" if args.shaping == "potential" and args.shape_capture else "") + (
        f"_idle{args.idle_penalty:g}" if args.idle_penalty else "") + (
        f"_bc{args.imitate // 1000}k" if args.imitate else "") + (
        "_tunit" if args.imitate and args.imitate_teacher else "") + (
        f"_iw{args.imitate_weight:g}" if args.imitate and args.imitate_weight != 1.0 else "") + (
        f"_vsunit{args.opp_model_envs}" if args.opp_model_envs else "") + (
        "_pt0" if args.imitate and args.imitate_pretrain == 0 else "") + (
        "_rwdefault" if args.reward == "default" else "") + (
        f"_eps{args.final_eps:g}" if args.final_eps != 0.05 else "") + (
        f"_g{args.gamma:g}" if args.gamma is not None else "") + (
        f"_paper_e{args.paper_eta:g}_gph{args.paper_gamma_ph:g}" if args.paper_reward else "")
    paper = (dict(gamma_ph=args.paper_gamma_ph, eta=args.paper_eta, mu_t=args.paper_mu_t, mu_z=args.paper_mu_z)
             if args.paper_reward else None)
    if args.paper_reward and (args.behaviors or args.algo == "ppo" or args.shaping != "none"):
        ap.error("--paper-reward: hex envs, dqn/ddqn, and no other --shaping")
    # Same discount in the shaping term as in the agent (SB3's default 0.99 for DQN and PPO).
    shaping = (dict(gamma=args.gamma if args.gamma is not None else 0.99, w_city=args.shape_city,
                    w_strength=args.shape_strength, scale=args.reward_scale, w_dist=args.shape_dist,
                    w_capture=args.shape_capture)
               if args.shaping == "potential" else None)
    # Network label: c64x7 = hex CNN with 64 channels x 7 layers, tf128x4 = transformer width 128 x 4 layers.
    arch_tag = (f"tf{args.tf_dim}x{args.tf_layers}" if args.arch == "transformer"
                else f"c{args.conv_channels}x{args.conv_layers}")
    run_name = args.run_name or (f"{args.algo}_{args.steps // 1000}k{buf_tag}_{space_tag}"
                                 f"_{arch_tag}{ws_tag}{shape_tag}_s{args.seed}")
    # Red runs live in <scenario>-red/ so their plots and tables never mix with Blue's.
    out_dir = args.out_root / (args.scenario + ("-red" if args.role == "red" else "")) / run_name
    (out_dir / "monitor").mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    device = "cuda" if th.cuda.is_available() else "cpu"
    # Env workers are separate processes; the main process only runs the network. Without a cap,
    # PyTorch starts one CPU thread per core on the node and oversubscribes it.
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    th.set_num_threads(max(1, min(4 if th.cuda.is_available() else 8, cpus - args.n_envs)))

    actions19 = args.actions == 19
    # --opp-model: the first --opp-model-envs training envs play that per-unit RL model, the rest args.opponent.
    # (monitor/env{k}.monitor.csv keeps them apart; the eval env always plays args.opponent.)
    opp_model = str(Path(args.opp_model).resolve()) if args.opp_model else None
    env_fns = [make_env(args.scenario, args.obs, actions19,
                        "unit-rl" if k < args.opp_model_envs else args.opponent, args.seed * 1000 + k,
                        str(out_dir / "monitor" / f"env{k}"), behaviors, args.role, shaping, args.idle_penalty,
                        args.unit_postures, args.mask_actions, args.paper_reward, paper, opp_model,
                        default_reward=args.reward == "default")
               for k in range(args.n_envs)]
    train_env = SubprocVecEnv(env_fns)
    # The main process holds no training env, so it can hold exactly one eval env.
    eval_env = DummyVecEnv([make_env(args.scenario, args.obs, actions19, args.opponent,
                                     args.seed * 1000 + 999, str(out_dir / "monitor" / "eval"), behaviors, args.role,
                                     unit_postures=args.unit_postures, mask=args.mask_actions,
                                     turn_info=args.paper_reward, default_reward=args.reward == "default")])

    if args.arch == "transformer":
        policy_kwargs = dict(features_extractor_class=HexTransformer, normalize_images=False,
                             features_extractor_kwargs=dict(d_model=args.tf_dim, n_layers=args.tf_layers,
                                                            n_heads=args.tf_heads))
    else:
        policy_kwargs = dict(features_extractor_class=HexCNN, normalize_images=False,
                             features_extractor_kwargs=dict(conv_channels=args.conv_channels,
                                                            conv_layers=args.conv_layers,
                                                            residual=args.residual))
    common = dict(policy_kwargs=policy_kwargs, verbose=1, seed=args.seed, device=device,
                  tensorboard_log=str(out_dir / "tb"))
    if args.lr is not None:
        common["learning_rate"] = args.lr
    if args.gamma is not None:
        common["gamma"] = args.gamma

    if args.algo == "ppo":
        model = PPO(ActorCriticCnnPolicy, train_env, n_steps=args.n_steps,
                    batch_size=args.batch_size or 256, **common)
    else:
        cls = DoubleDQN if args.algo == "ddqn" else LoggedDQN
        if args.wake_steps:
            # One collection = the whole wake phase (train_freq counts per env); one train() call = the sleep.
            # The target net is synced at the end of each sleep, so SB3's own target update is switched off.
            schedule = dict(train_freq=(args.wake_steps // args.n_envs, "step"), gradient_steps=args.sleep_steps,
                            target_update_interval=10 ** 12)
        else:
            # train_freq is per env, so with n envs: 4*n transitions per collection, n gradient steps
            # = SB3's single-env ratio of one update per 4 transitions.
            schedule = dict(train_freq=4, gradient_steps=args.n_envs, target_update_interval=args.target_update)
        model = cls(DQNCnnPolicy, train_env, buffer_size=args.buffer_size,
                    learning_starts=0 if args.imitate else args.learning_starts, batch_size=args.batch_size or 64,
                    exploration_initial_eps=args.imitate_eps if args.imitate else 1.0,
                    exploration_fraction=args.exploration_fraction, exploration_final_eps=args.final_eps,
                    optimize_memory_usage=not args.no_optimize_memory,
                    replay_buffer_kwargs=dict(handle_timeout_termination=False),
                    replay_buffer_class=PhaseDiscountBuffer if args.paper_reward else None, **schedule, **common)
        model.sync_target_after_train = bool(args.wake_steps)
        if args.mask_actions:
            model.action_mask_n = int(train_env.action_space.n)

    config = dict(vars(args), run_name=run_name, out_root=str(args.out_root), device=device,
                  gpu=th.cuda.get_device_name(0) if device == "cuda" else None,
                  host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                  obs_shape=list(train_env.observation_space.shape),
                  n_actions=int(train_env.action_space.n),
                  reward=("potential shaping " + json.dumps(shaping)) if shaping else
                         ("BoronRewArt (Atlatl default)" if args.reward == "default" else "RawRewArt (raw score delta)"),
                  shaping_params=shaping, shape_tag=shape_tag,
                  model_class=type(model).__name__,
                  n_params=sum(p.numel() for p in model.policy.parameters()),
                  started=time.strftime("%Y-%m-%d %H:%M:%S"),
                  action_space=space_tag, behaviors=behaviors, arch_tag=arch_tag)
    if behaviors:   # multigym ignores these two; record what actually ran
        config.update(obs=f"multigym{config['obs_shape'][0]}", actions=len(behaviors))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2), flush=True)

    # Readable wandb name, e.g. Red_72_dqn_Action7_1M, Blue_36_ppo_Behav-pass-agg.
    # <side>_<game length in phases>_<algo>_<action space>[_<replay buffer>]; PPO has no buffer.
    import server as _srv   # the eval env above initialised the game server in this process
    phases = _srv.server.game.parameters()["score"]["maxPhases"]
    def _short(n):
        return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k"
    space_label = (f"{'Unit' if args.unit_postures else 'Behav'}-{'-'.join(behaviors)}" if behaviors
                   else f"Action{args.actions}" + ("_Masked" if args.mask_actions else ""))
    display_name = f"{args.role.capitalize()}_{phases}_{args.algo}_{space_label}" + (
        f"_{_short(args.buffer_size)}" if args.algo in ("dqn", "ddqn") else "") + (
        f"_WS{_short(args.wake_steps)}" if args.wake_steps else "") + (
        "_TF" if args.arch == "transformer" else "") + ("_Shaped" if shaping else "") + (
        ("_ImitUnitRL" if args.imitate_teacher else "_Imit") if args.imitate else "") + (f"_Gamma{args.gamma:g}" if args.gamma is not None else "") + (
        "_PaperReward" if args.paper_reward else "")
    config.update(display_name=display_name, max_phases=phases)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    run = None
    if args.wandb_project:
        import wandb
        # Must start before model.learn() creates the TensorBoard writer, so the sync hooks it.
        # Everything SB3 logs (rollout/ep_rew_mean, train/loss, eval/*, ...) then streams live,
        # with the x-axis = total env steps.
        run = wandb.init(
            project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
            group=args.wandb_group or (f"{args.scenario}_{args.role}_{space_tag}"
                                       f"_{arch_tag}"),
            name=display_name, job_type=args.algo, config=config, dir=str(out_dir),
            tags=[args.algo, f"{args.steps // 1000}k", space_tag, args.scenario, args.role, arch_tag]
                 + ([f"buffer{args.buffer_size // 1000}k"] if buf_tag else [])
                 + ([f"wake-sleep{args.wake_steps // 1000}k"] if args.wake_steps else [])
                 + (["shaped-pbrs"] if shaping else []),
            sync_tensorboard=True, save_code=True)
        print(f"wandb: {run.url or '(offline) ' + run.dir}", flush=True)

    if args.imitate:
        t_im = time.time()
        if args.imitate_teacher:
            train_env.env_method("set_teacher", str(Path(args.imitate_teacher).resolve()))
            print(f"imitation teacher: per-unit model {args.imitate_teacher}", flush=True)
        e_obs, e_act, e_scores = collect_expert(model, train_env, args.imitate)
        model.expert_obs = th.as_tensor(e_obs, device=model.device)
        model.expert_act = th.as_tensor(e_act, device=model.device).long().view(-1, 1)
        model.imitate_weight, model.imitate_margin = args.imitate_weight, args.imitate_margin
        del e_obs
        print(f"expert: {len(e_act)} transitions, {len(e_scores)} games, mean score "
              f"{np.mean(e_scores) if e_scores else float('nan'):.1f}, wait share {np.mean(e_act == 0):.2f}", flush=True)
        pretrain(model, args.imitate_pretrain, args.batch_size or 64)
        m, sd = evaluate_policy(model, eval_env, n_eval_episodes=3, deterministic=True)
        print(f"after pretraining: eval mean {m:.1f} +- {sd:.1f}  ({time.time() - t_im:.0f}s)", flush=True)
        config.update(expert_games=len(e_scores), expert_mean_score=float(np.mean(e_scores)) if e_scores else None,
                      pretrain_eval_mean=float(m))
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    save_at = [int(x) for x in args.save_at.split(",") if x.strip()]
    callback = CsvEvalCallback(eval_env, args.eval_every, args.eval_episodes, out_dir, save_at)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callback, tb_log_name="run")
    model.save(out_dir / "final_model")

    config.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), train_seconds=round(time.time() - t0, 1),
                  steps_per_second=round(args.steps / (time.time() - t0), 1), best_eval_mean=callback.best)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    if run is not None:
        run.summary.update({"best_eval_mean": callback.best, "train_seconds": config["train_seconds"],
                            "steps_per_second": config["steps_per_second"]})
        run.finish()
    print(f"done: {out_dir}  best eval mean {callback.best:.1f}  "
          f"{config['steps_per_second']} steps/s", flush=True)
    train_env.close()


if __name__ == "__main__":
    main()
