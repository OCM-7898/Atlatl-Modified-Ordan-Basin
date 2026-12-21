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

OBS_CHANNELS = {"gym": 3, "gym12": 12, "gym13": 13, "gym14": 14, "gym16": 16, "gym18": 18, "gym18_fixed": 18}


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
    def __init__(self, observation_space: gym.spaces.Box, features_dim=512, conv_channels=64,
                 conv_layers=7, residual=False, layer_norm=False):
        super().__init__(observation_space, features_dim)
        in_ch = observation_space.shape[0]
        layers = OrderedDict(conv0=HexBlock(in_ch, conv_channels, residual=False))
        for i in range(conv_layers):
            layers[f"conv{i + 1}"] = HexBlock(conv_channels, conv_channels, residual)
        layers["flatten"] = nn.Flatten()
        self.cnn = nn.Sequential(layers)
        with th.no_grad():
            n_flat = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
        norm = [nn.LayerNorm(features_dim)] if layer_norm else []
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), *norm, nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs.float()))


class HexTransformer(BaseFeaturesExtractor):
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
        x = obs.float().flatten(2).transpose(1, 2)
        return self.linear(self.per_hex(self.norm(self.encoder(self.embed(x) + self.pos))))


class LoggedDQN(DQN):
    double = False
    sync_target_after_train = False
    action_mask_n = 0
    expert_obs = None
    expert_act = None
    imitate_weight = 0.0
    imitate_margin = 10.0

    guided_explore = 0.0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["expert_obs", "expert_act", "guided_explore"]

    def _margin_loss(self, batch_size):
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
                next_actions = self._masked(self.q_net(next_obs), next_obs).argmax(dim=1, keepdim=True)
                next_q_values = th.gather(self.q_net_target(next_obs), 1, next_actions)
            else:
                next_q_values = self._masked(self.q_net_target(next_obs), next_obs).max(dim=1, keepdim=True)[0]
            target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
        current_q_values = th.gather(self.q_net(replay_data.observations), 1, replay_data.actions.long())
        return F.smooth_l1_loss(current_q_values, target_q_values), current_q_values

    def _legal(self, obs):
        flat = obs[:, -1].reshape(obs.shape[0], -1)[:, :self.action_mask_n]
        return flat > 0.5

    def _masked(self, q, obs):
        return q.masked_fill(~self._legal(obs), -1e9) if self.action_mask_n else q

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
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
            explore = np.flatnonzero(np.random.rand(len(batch)) < self.exploration_rate)
            guided = []
            if self.guided_explore and self.env is not None and len(batch) == self.env.num_envs:
                guided = [int(i) for i in explore if np.random.rand() < self.guided_explore]
            if guided:
                for i, a in zip(guided, self.env.env_method("expert_action", indices=guided)):
                    actions[i] = a if legal[i, a] else 0
            if self.guided_explore:
                self.logger.record_mean("rollout/guided_frac", len(guided) / len(batch))
            for i in explore:
                if i not in guided:
                    actions[i] = np.random.choice(np.flatnonzero(legal[i]))
        return (actions[0] if single else actions), state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if not self.action_mask_n or self.num_timesteps >= learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        legal = self._legal(np.asarray(self._last_obs))
        action = np.array([np.random.choice(np.flatnonzero(m)) for m in legal])
        return action, action

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        if "train/grad_norm" not in self.logger.name_to_value:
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
    double = True


class MaskedActorCriticPolicy(ActorCriticCnnPolicy):
    def __init__(self, *args, action_mask_n=0, **kwargs):
        self.action_mask_n = action_mask_n
        self._legal = None
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), action_mask_n=self.action_mask_n)

    def _set_legal(self, obs):
        self._legal = obs[:, -1].reshape(obs.shape[0], -1)[:, :self.action_mask_n] > 0.5

    def forward(self, obs, deterministic=False):
        self._set_legal(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._set_legal(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs):
        self._set_legal(obs)
        return super().get_distribution(obs)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi).masked_fill(~self._legal, -1e8)
        return self.action_dist.proba_distribution(action_logits=logits)


class PotentialShaping(gym.Wrapper):
    def __init__(self, env, role, gamma, w_city, w_strength, scale, w_dist=0.0, w_capture=0.0):
        super().__init__(env)
        self.own, self.opp = role, ("red" if role == "blue" else "blue")
        self.gamma, self.w_city, self.w_strength, self.scale = gamma, w_city, w_strength, scale
        self.w_dist = w_dist
        self.w_capture = w_capture
        self.max_dist = None

    def city_distance(self, ai):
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
    def __init__(self, role, eta=4.0, kappa=1.0, tau=1.0, mu_t=0.5, mu_z=1.0):
        self.own, self.opp = role, ("red" if role == "blue" else "blue")
        self.eta, self.kappa, self.tau, self.mu_t, self.mu_z = eta, kappa, tau, mu_t, mu_z
        self.table = None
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


class CoverageShaping(gym.Wrapper):
    score_scale = 1.0

    def __init__(self, env, role, gamma, score_scale=1.0, **potential_kwargs):
        super().__init__(env)
        self.gamma = gamma
        self.score_scale = score_scale
        self.phi = CoveragePotential(role, **potential_kwargs)
        self.v = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        import server
        self.v = self.phi(server.getGymAI())
        return obs, info

    def step(self, action):
        import server
        obs, reward, terminated, truncated, info = self.env.step(action)
        v_next = 0.0 if terminated else self.phi(server.getGymAI())
        shaped = reward + (self.gamma * v_next - self.v) / self.score_scale
        self.v = v_next
        return obs, shaped, terminated, truncated, dict(info, raw_reward=reward)


class TogetherPotential:
    def __init__(self, role, k=10.0):
        self.own, self.k = role, k

    def __call__(self, ai):
        units = [u for u in ai.unitData.units() if not u.ineffective and u.hex is not None]
        ours = [u for u in units if u.faction == self.own]
        theirs = [u for u in units if u.faction != self.own]
        hits = {u.uniqueId: {t.uniqueId for t in u.findFireTargets(ai.unitData)} for u in units}
        total = 0.0
        for j in theirs:
            attackers = [u for u in ours if j.uniqueId in hits[u.uniqueId]]
            if not attackers:
                continue
            ids = {u.uniqueId for u in attackers}
            a = sum(u.currentStrength for u in attackers)
            t = sum(e.currentStrength for e in theirs if hits[e.uniqueId] & ids)
            total += a - t
        return self.k * total / 100.0


class TogetherShaping(CoverageShaping):
    def __init__(self, env, role, gamma, k=10.0):
        gym.Wrapper.__init__(self, env)
        self.gamma = gamma
        self.phi = TogetherPotential(role, k)
        self.v = 0.0


class CityValuePotential:
    def __init__(self, role):
        self.own = role
        self.p = None

    def __call__(self, ai):
        import server
        if self.p is None:
            sc = server.server.game.parameters()["score"]
            self.p = sc["cityScore"] / max(1, len(getattr(ai, "city_owners", None) or {}))
        occ = ai.unitData.occupancy
        held = 0
        for c, owner in (getattr(ai, "city_owners", None) or {}).items():
            if occ.get(c):
                owner = occ[c][0].faction
            held += (owner == self.own) - (owner not in (self.own, "neutral"))
        return self.p * max(ai.maxPhases - ai.phaseCount, 0) * held


class CityValueShaping(CoverageShaping):
    def __init__(self, env, role, gamma=1.0):
        gym.Wrapper.__init__(self, env)
        self.gamma = 1.0
        self.phi = CityValuePotential(role)
        self.v = 0.0


class TurnInfoObs(gym.ObservationWrapper):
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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discounts = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.discounts[self.pos] = np.array([info.get("discount", 1.0) for info in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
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
    if attack is None:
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
    attack = teacher_posture(teacher)
    return 0 if attack is None else expert_action(n, attack=attack)


class ActionKindCount(gym.Wrapper):
    counts = None

    def __init__(self, env):
        super().__init__(env)
        self.n = int(env.action_space.n)
        ActionKindCount.counts = dict(wait=0, move=0, fire=0, illegal=0)

    def step(self, action):
        import server
        a = int(action)
        kind = "wait"
        if a > 0:
            ai = server.getGymAI()
            mover = ai.nextMover()
            kind = "illegal"
            if mover is not None and mover.hex is not None:
                hex = mover.hex
                d = (ai.oddXOffsets18 if hex.x_offset % 2 else ai.evenXOffsets18)[a - 1]
                h = ai.mapData.hexIndex.get(f"hex-{hex.x_offset + d[0]}-{hex.y_offset + d[1]}")
                if h is not None and h in mover.findMoveTargets(ai.mapData, ai.unitData):
                    kind = "move"
                elif h is not None and h in [f.hex for f in mover.findFireTargets(ai.unitData)]:
                    kind = "fire"
        ActionKindCount.counts[kind] += 1
        return self.env.step(action)


class ActionMaskObs(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.n = int(env.action_space.n)
        c, h, w = env.observation_space.shape
        assert h * w >= self.n, "map too small to hold the action mask"
        self.observation_space = gym.spaces.Box(0.0, 1.0, (c + 1, h, w), np.float32)

    teacher = None

    def expert_action(self):
        if self.teacher is not None:
            return teacher_action(self.n, self.teacher)
        return expert_action(self.n)

    def set_teacher(self, path):
        self.teacher = DoubleDQN.load(path, device="cpu")
        return True

    def observation(self, obs):
        ch = np.zeros(obs.shape[1:], dtype=np.float32)
        ch.flat[:self.n] = legal_actions(self.n)[0]
        return np.concatenate([np.asarray(obs, dtype=np.float32), ch[None]], axis=0)


class BlendClock(gym.Wrapper):
    def __init__(self, env, rewart_cls, ramp_own_steps):
        super().__init__(env)
        self.rewart_cls, self.ramp, self.n = rewart_cls, max(1, ramp_own_steps), 0

    def step(self, action):
        self.n += 1
        self.rewart_cls.w = min(1.0, self.n / self.ramp)
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["blend_w"] = self.rewart_cls.w
        return obs, reward, terminated, truncated, info


class IdlePenalty(gym.Wrapper):
    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def idle(self, action):
        import server
        ai = server.getGymAI()
        legal, mover = legal_actions(int(self.env.action_space.n))
        if mover is None or mover.hex is None or mover.hex.id in (getattr(ai, "city_owners", None) or {}):
            return False
        if not legal[1:].any():
            return False
        return action == 0 or not legal[action]

    def step(self, action):
        idle = self.idle(int(action))
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward - self.penalty * idle, terminated, truncated, info


def make_env(scenario, obs, actions19, opponent, seed, monitor_path, behaviors=None, role="blue", shaping=None,
             idle_penalty=0.0, unit_postures=False, mask=False, turn_info=False, paper=None, opp_model=None,
             default_reward=False, live_obs=False, blend_ramp=0, score_scale=1.0, shuffle_units=False):
    def _init():
        os.chdir(SERVER_DIR)
        if str(SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(SERVER_DIR))
        import server
        from ai.gym_ai_surrogate import RawRewArt
        th.set_num_threads(1)
        random.seed(seed)
        np.random.seed(seed)
        if opponent == "unit-rl":
            import airegistry
            import ai.unit_rl_opponent as unit_opp
            unit_opp.AI.model = DoubleDQN.load(opp_model, device="cpu")
        if behaviors:
            import multigym
            env = multigym.GymEnvironment(role=role, subAIs=list(behaviors), versusAI=opponent,
                                          scenario=scenario, actions19=False, saveReplay=False, verbose=False,
                                          gymAI="multigym-unit" if unit_postures else
                                          ("multigym-live" if live_obs else "multigym"))
        else:
            import gym_interface
            env = gym_interface.GymEnvironment(role=role, versusAI=opponent, scenario=scenario,
                                               ai=obs, actions19=actions19, saveReplay=False, verbose=False)
        blend_cls = None
        if blend_ramp:
            from ai.gym_ai_surrogate import BoronRewArt
            sign = -1.0 if role == "red" else 1.0

            class BlendRewArt(BoronRewArt):
                w = 0.0

                def engineeredReward(self, raw_reward, unitData, is_terminal=False):
                    own = sign * raw_reward
                    stock = super().engineeredReward(own, unitData, is_terminal)
                    return (1.0 - BlendRewArt.w) * stock + BlendRewArt.w * own
            server.getGymAI().rewart_class = blend_cls = BlendRewArt
        elif not default_reward:
            if score_scale != 1.0:
                class ScaledRewArt(RawRewArt):
                    def engineeredReward(self, reward, unitData=None, is_terminal=False):
                        return super().engineeredReward(reward, unitData, is_terminal) / score_scale
                server.getGymAI().rewart_class = ScaledRewArt
            else:
                server.getGymAI().rewart_class = RawRewArt
        elif role == "red":
            from ai.gym_ai_surrogate import BoronRewArt

            class BoronRewArtRed(BoronRewArt):
                def engineeredReward(self, raw_reward, unitData, is_terminal=False):
                    return super().engineeredReward(-raw_reward, unitData, is_terminal)
            server.getGymAI().rewart_class = BoronRewArtRed
        if default_reward and score_scale != 1.0:
            class ScaledDefaultRewArt(server.getGymAI().rewart_class):
                def engineeredReward(self, raw_reward, unitData, is_terminal=False):
                    return super().engineeredReward(raw_reward, unitData, is_terminal) / score_scale
            server.getGymAI().rewart_class = ScaledDefaultRewArt
        if shuffle_units:
            server.getGymAI().shuffle_units = True
        env = Monitor(env, filename=monitor_path, info_keywords=("score",))
        if blend_cls is not None:
            env = BlendClock(env, blend_cls, blend_ramp)
        if turn_info and not behaviors:
            env = TurnInfoObs(env)
        if mask and not behaviors:
            env = ActionMaskObs(env)
        if idle_penalty and not behaviors:
            env = IdlePenalty(env, idle_penalty)
        if shaping:
            kw = dict(shaping)
            if kw.pop("together", False):
                env = TogetherShaping(env, role, **kw)
            elif kw.pop("cityvalue", False):
                env = CityValueShaping(env, role, **kw)
            else:
                env = (CoverageShaping if kw.pop("coverage", False) else PotentialShaping)(env, role, **kw)
        if paper:
            env = PaperReward(env, role, **paper)
        return env
    return _init


class CsvEvalCallback(BaseCallback):
    def __init__(self, eval_env, every, n_episodes, out_dir, save_at=()):
        super().__init__()
        self.eval_env, self.every, self.n_episodes = eval_env, every, n_episodes
        self.out_dir = Path(out_dir)
        self.save_at = sorted(save_at)
        self.next_at = every
        self.last_eval_at = -1
        self.best = -np.inf
        self.t0 = time.time()
        self.csv_path = self.out_dir / "eval.csv"
        self.mix = ActionKindCount.counts is not None
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "wall_s", "mean", "std", "min", "max", "mean_len", "n"]
                                   + (["wait", "move", "fire", "illegal"] if self.mix else []))

    def _evaluate(self):
        self.last_eval_at = self.num_timesteps
        if self.mix:
            for k in ActionKindCount.counts:
                ActionKindCount.counts[k] = 0
        rewards, lengths = evaluate_policy(self.model, self.eval_env, n_eval_episodes=self.n_episodes,
                                           deterministic=True, return_episode_rewards=True)
        row = [self.num_timesteps, round(time.time() - self.t0, 1), float(np.mean(rewards)),
               float(np.std(rewards)), float(np.min(rewards)), float(np.max(rewards)),
               float(np.mean(lengths)), len(rewards)]
        if self.mix:
            c = ActionKindCount.counts
            tot = max(1, sum(c.values()))
            row += [round(c[k] / tot, 4) for k in ("wait", "move", "fire", "illegal")]
            for k in ("wait", "move", "fire", "illegal"):
                self.logger.record(f"eval/{k}_share", c[k] / tot)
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
        self.logger.dump(self.num_timesteps)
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
        if self.num_timesteps - self.last_eval_at > self.every // 10:
            self._evaluate()


def collect_expert(model, env, n_steps):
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
    ap.add_argument("--score-scale", type=float, default=1.0,
                    help="--reward raw: divide the score change by this in training (10 = one city held for one "
                         "phase counts as 1). eval.csv stays in game score")
    ap.add_argument("--n-step", type=int, default=1, help="dqn / ddqn: multi-step TD, look this many steps ahead")
    ap.add_argument("--layer-norm", action="store_true",
                    help="hex CNN: LayerNorm on the 512 features, before their ReLU")
    ap.add_argument("--tf-dim", type=int, default=128, help="transformer token width")
    ap.add_argument("--tf-layers", type=int, default=4)
    ap.add_argument("--tf-heads", type=int, default=4)
    ap.add_argument("--n-envs", type=int, default=8, help="parallel environment processes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--save-at", default="", help="comma list of step counts to keep model snapshots, "
                                                  "e.g. 500000,1000000,1200000 -> model_500k.zip, ...")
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
    ap.add_argument("--n-steps", type=int, default=512, help="PPO rollout length per env")
    ap.add_argument("--batch-size", type=int, default=None, help="default: 256 for PPO, 64 for DQN")
    ap.add_argument("--lr", type=float, default=None, help="default: SB3's (3e-4 PPO, 1e-4 DQN)")
    ap.add_argument("--gamma", type=float, default=None,
                    help="discount factor; default SB3's 0.99. Longer games may want 0.995-0.999.")
    ap.add_argument("--shuffle-units", action="store_true",
                    help="gym18_fixed: own units act in a new random order every phase")
    ap.add_argument("--live-obs", action="store_true",
                    help="--behaviors without --unit-postures: build the observation from the live board "
                         "(ai/multigym_live_ai.py) instead of multigym_ai's initial state. Run tag: _live")
    ap.add_argument("--together-k", type=float, default=10.0,
                    help="--shaping together: points per 100 strength of local advantage (10 = one city, one phase)")
    ap.add_argument("--shaping", default="none", choices=["none", "potential", "coverage", "together", "cityvalue"],
                    help="potential: reward = (score change + gamma*V(next) - V(now)) / --reward-scale; "
                         "coverage: score change + gamma*Phi(next) - Phi(now), Phi = the paper's city-coverage "
                         "potential (--paper-eta, --paper-mu-t, --paper-mu-z), nothing else changed")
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
    ap.add_argument("--log-action-mix", action="store_true",
                    help="hex actions: also write the wait/move/fire/illegal share of each evaluation's games to "
                         "eval.csv (and eval/*_share)")
    ap.add_argument("--guided-explore", type=float, default=0.0,
                    help="share of exploration steps that play pass-agg's move instead of a random legal move "
                         "(hex actions with --mask-actions only; no imitation loss)")
    ap.add_argument("--init-model", type=str, default=None,
                    help="start from this saved model's weights (.zip, same network and action space), e.g. a 1M "
                         "checkpoint of a default-reward run, then keep training on --reward")
    ap.add_argument("--init-eps", type=float, default=0.1, help="starting exploration rate with --init-model")
    ap.add_argument("--final-eps", type=float, default=0.05, help="exploration rate after the decay (SB3: 0.05)")
    ap.add_argument("--blend-ramp", type=int, default=1_500_000,
                    help="--reward blend: training steps over which w goes from 0 (all default) to 1 (all game score)")
    ap.add_argument("--reward", default="raw", choices=["raw", "default", "blend"],
                    help="raw = change in game score (RawRewArt, what every run uses); default = Atlatl's stock "
                         "BoronRewArt (sign-flipped first for Red), for the before/after comparison. eval.csv is then in that "
                         "reward's units; game scores are in monitor/*.monitor.csv and the 25-game tests")
    ap.add_argument("--opp-model", type=str, default=None,
                    help="per-unit posture model (.zip) of the OTHER side, used as a training opponent")
    ap.add_argument("--opp-model-envs", type=int, default=0,
                    help="how many of the --n-envs training envs play against --opp-model (the rest: --opponent)")
    ap.add_argument("--out-root", type=Path, default=REPO_DIR / "models")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--wandb-project", default=None, help="enable wandb logging to this project")
    ap.add_argument("--wandb-entity", default=None, help="wandb user or team (default: your default entity)")
    ap.add_argument("--wandb-group", default=None, help="default: <scenario>_<obs>_a<actions>_c<ch>x<layers>")
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline"],
                    help="offline writes locally; upload later with `wandb sync`")
    args = ap.parse_args()

    behaviors = [b.strip() for b in re.split(r"[,:]", args.behaviors) if b.strip()] if args.behaviors else None
    if args.unit_postures and behaviors != ["pass", "agg"]:
        ap.error("--unit-postures needs --behaviors pass,agg (action 0 = pass, 1 = agg)")
    if args.mask_actions and behaviors:
        ap.error("--mask-actions is for the hex action spaces")
    if args.shuffle_units and (behaviors or args.obs != "gym18_fixed"):
        ap.error("--shuffle-units needs --obs gym18_fixed")
    if args.imitate and args.algo == "ppo":
        ap.error("--imitate: dqn / ddqn only")
    if args.imitate and not args.mask_actions:
        ap.error("--imitate needs --mask-actions (hex action spaces, dqn / ddqn)")
    if args.reward == "blend" and (args.shaping != "none" or args.paper_reward or args.behaviors):
        ap.error("--reward blend: hex envs only, no --shaping / --paper-reward")
    if args.reward == "default" and (args.shaping == "potential" or args.paper_reward):
        ap.error("--reward default: only --shaping coverage can be added (it is added on top of the stock reward)")
    if args.score_scale != 1.0 and (args.reward == "blend" or args.shaping not in ("none", "coverage") or args.paper_reward):
        ap.error("--score-scale: with --reward raw or default, alone or with --shaping coverage")
    if args.n_step > 1 and (args.algo == "ppo" or args.paper_reward or args.shaping != "none"):
        ap.error("--n-step: dqn / ddqn, without --shaping / --paper-reward")
    if args.live_obs and (not behaviors or args.unit_postures):
        ap.error("--live-obs is for --behaviors without --unit-postures (the other envs already use the live board)")
    space_tag = (f"{'unit' if args.unit_postures else 'beh'}-{'-'.join(behaviors)}{'_live' if args.live_obs else ''}"
                 if behaviors
                 else f"{args.obs}_a{args.actions}" + ("_mask" if args.mask_actions else ""))
    buf_tag = f"_b{args.buffer_size // 1000}k" if args.algo in ("dqn", "ddqn") else ""
    if args.wake_steps:
        if args.algo == "ppo":
            ap.error("--wake-steps is for dqn / ddqn (PPO already alternates rollout and training)")
        if args.wake_steps % args.n_envs:
            ap.error(f"--wake-steps must be a multiple of --n-envs ({args.n_envs})")
        args.sleep_steps = args.sleep_steps or args.wake_steps // 4
    ws_tag = f"_ws{args.wake_steps // 1000}k" if args.wake_steps else ""
    shape_tag = ("_pbrs" if args.shaping == "potential" else "") + (
        f"_phi_e{args.paper_eta:g}" if args.shaping == "coverage" else "") + (
        f"_tog_k{args.together_k:g}" if args.shaping == "together" else "") + (
        "_cityval" if args.shaping == "cityvalue" else "") + (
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
        f"_rwblend{args.blend_ramp // 1000}k" if args.reward == "blend" else "") + (
        f"_eps{args.final_eps:g}" if args.final_eps != 0.05 else "") + (
        f"_g{args.gamma:g}" if args.gamma is not None else "") + (
        f"_paper_e{args.paper_eta:g}_gph{args.paper_gamma_ph:g}" if args.paper_reward else "") + (
        "_init" if args.init_model else "") + (
        f"_div{args.score_scale:g}" if args.score_scale != 1.0 else "") + (
        f"_n{args.n_step}" if args.n_step > 1 else "") + (
        f"_guided{args.guided_explore:g}" if args.guided_explore else "") + (
        "_shuf" if args.shuffle_units else "")
    paper = (dict(gamma_ph=args.paper_gamma_ph, eta=args.paper_eta, mu_t=args.paper_mu_t, mu_z=args.paper_mu_z)
             if args.paper_reward else None)
    if args.paper_reward and (args.behaviors or args.algo == "ppo" or args.shaping != "none"):
        ap.error("--paper-reward: hex envs, dqn/ddqn, and no other --shaping")
    shaping = (dict(gamma=args.gamma if args.gamma is not None else 0.99, w_city=args.shape_city,
                    w_strength=args.shape_strength, scale=args.reward_scale, w_dist=args.shape_dist,
                    w_capture=args.shape_capture)
               if args.shaping == "potential" else
               dict(coverage=True, gamma=args.gamma if args.gamma is not None else 0.99, eta=args.paper_eta,
                    score_scale=args.score_scale,
                    mu_t=args.paper_mu_t, mu_z=args.paper_mu_z)
               if args.shaping == "coverage" else
               dict(together=True, gamma=args.gamma if args.gamma is not None else 0.99, k=args.together_k)
               if args.shaping == "together" else
               dict(cityvalue=True) if args.shaping == "cityvalue" else None)
    arch_tag = (f"tf{args.tf_dim}x{args.tf_layers}" if args.arch == "transformer"
                else f"c{args.conv_channels}x{args.conv_layers}" + ("ln" if args.layer_norm else ""))
    run_name = args.run_name or (f"{args.algo}_{args.steps // 1000}k{buf_tag}_{space_tag}"
                                 f"_{arch_tag}{ws_tag}{shape_tag}_s{args.seed}")
    out_dir = args.out_root / (args.scenario + ("-red" if args.role == "red" else "")) / run_name
    (out_dir / "monitor").mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    device = "cuda" if th.cuda.is_available() else "cpu"
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    th.set_num_threads(max(1, min(4 if th.cuda.is_available() else 8, cpus - args.n_envs)))

    actions19 = args.actions == 19
    opp_model = str(Path(args.opp_model).resolve()) if args.opp_model else None
    env_fns = [make_env(args.scenario, args.obs, actions19,
                        "unit-rl" if k < args.opp_model_envs else args.opponent, args.seed * 1000 + k,
                        str(out_dir / "monitor" / f"env{k}"), behaviors, args.role, shaping, args.idle_penalty,
                        args.unit_postures, args.mask_actions, args.paper_reward, paper, opp_model,
                        default_reward=args.reward == "default", live_obs=args.live_obs,
                        blend_ramp=args.blend_ramp // args.n_envs if args.reward == "blend" else 0,
                        score_scale=args.score_scale, shuffle_units=args.shuffle_units)
               for k in range(args.n_envs)]
    train_env = SubprocVecEnv(env_fns)
    eval_env = DummyVecEnv([make_env(args.scenario, args.obs, actions19, args.opponent,
                                     args.seed * 1000 + 999, str(out_dir / "monitor" / "eval"), behaviors, args.role,
                                     unit_postures=args.unit_postures, mask=args.mask_actions,
                                     turn_info=args.paper_reward, default_reward=args.reward == "default",
                                     live_obs=args.live_obs, shuffle_units=args.shuffle_units)])
    if args.log_action_mix:
        eval_env.envs[0] = ActionKindCount(eval_env.envs[0])

    if args.arch == "transformer":
        policy_kwargs = dict(features_extractor_class=HexTransformer, normalize_images=False,
                             features_extractor_kwargs=dict(d_model=args.tf_dim, n_layers=args.tf_layers,
                                                            n_heads=args.tf_heads))
    else:
        policy_kwargs = dict(features_extractor_class=HexCNN, normalize_images=False,
                             features_extractor_kwargs=dict(conv_channels=args.conv_channels,
                                                            conv_layers=args.conv_layers,
                                                            residual=args.residual,
                                                            layer_norm=args.layer_norm))
    common = dict(policy_kwargs=policy_kwargs, verbose=1, seed=args.seed, device=device,
                  tensorboard_log=str(out_dir / "tb"))
    if args.lr is not None:
        common["learning_rate"] = args.lr
    if args.gamma is not None:
        common["gamma"] = args.gamma

    if args.algo == "ppo":
        if args.layer_norm:
            policy_kwargs["activation_fn"] = nn.ReLU
        if args.mask_actions:
            policy_kwargs["action_mask_n"] = int(train_env.action_space.n)
        model = PPO(MaskedActorCriticPolicy if args.mask_actions else ActorCriticCnnPolicy, train_env, n_steps=args.n_steps,
                    batch_size=args.batch_size or 256, **common)
    else:
        cls = DoubleDQN if args.algo == "ddqn" else LoggedDQN
        if args.wake_steps:
            schedule = dict(train_freq=(args.wake_steps // args.n_envs, "step"), gradient_steps=args.sleep_steps,
                            target_update_interval=10 ** 12)
        else:
            schedule = dict(train_freq=4, gradient_steps=args.n_envs, target_update_interval=args.target_update)
        model = cls(DQNCnnPolicy, train_env, buffer_size=args.buffer_size,
                    learning_starts=0 if args.imitate else args.learning_starts, batch_size=args.batch_size or 64,
                    exploration_initial_eps=(args.imitate_eps if args.imitate else
                                             args.init_eps if args.init_model else 1.0),
                    exploration_fraction=args.exploration_fraction, exploration_final_eps=args.final_eps,
                    optimize_memory_usage=not args.no_optimize_memory and args.n_step == 1,
                    n_steps=args.n_step,
                    replay_buffer_kwargs=dict(handle_timeout_termination=False),
                    replay_buffer_class=PhaseDiscountBuffer if args.paper_reward else None, **schedule, **common)
        model.sync_target_after_train = bool(args.wake_steps)
        if args.mask_actions:
            model.action_mask_n = int(train_env.action_space.n)
        if args.guided_explore:
            assert args.mask_actions and not behaviors, "--guided-explore needs --mask-actions and hex actions"
            model.guided_explore = args.guided_explore
        if args.init_model:
            model.set_parameters(str(Path(args.init_model).resolve()), exact_match=True, device=device)
            print(f"init: weights from {args.init_model}", flush=True)

    config = dict(vars(args), run_name=run_name, out_root=str(args.out_root), device=device,
                  gpu=th.cuda.get_device_name(0) if device == "cuda" else None,
                  host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                  obs_shape=list(train_env.observation_space.shape),
                  n_actions=int(train_env.action_space.n),
                  reward=("potential shaping " + json.dumps(shaping)) if shaping else
                         ("BoronRewArt (Atlatl default)" if args.reward == "default" else
                          f"blend: (1-w)*BoronRewArt + w*RawRewArt, w 0->1 over {args.blend_ramp} steps; "
                          "eval env: RawRewArt" if args.reward == "blend" else "RawRewArt (raw score delta)"),
                  shaping_params=shaping, shape_tag=shape_tag,
                  model_class=type(model).__name__,
                  n_params=sum(p.numel() for p in model.policy.parameters()),
                  started=time.strftime("%Y-%m-%d %H:%M:%S"),
                  action_space=space_tag, behaviors=behaviors, arch_tag=arch_tag)
    if behaviors:
        config.update(obs=f"multigym{config['obs_shape'][0]}", actions=len(behaviors))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2), flush=True)

    import server as _srv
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
        "_PaperReward" if args.paper_reward else "") + ("_Init" if args.init_model else "")
    config.update(display_name=display_name, max_phases=phases)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    run = None
    if args.wandb_project:
        import wandb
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
