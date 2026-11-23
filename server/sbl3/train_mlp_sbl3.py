import os
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))
os.chdir(SERVER_DIR)

MODELS_DIR = SERVER_DIR.parent / "models"
LOG_DIR = MODELS_DIR / "logs" / "2_mlp_ppo"
LOG_DIR.mkdir(parents=True, exist_ok=True)

import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.preprocessing import is_image_space

import gym_interface
import server
from ai.gym_ai_surrogate import RawRewArt
import random

import numpy
import torch

print(f"Running from server directory: {SERVER_DIR}")

# Comment out to use an automatically selected seed
# Uncomment for reproducible runs
seed = 12345
random.seed(seed)
numpy.random.seed(seed)
torch.manual_seed(seed)

# Upstream default here is scenario="atomic-city.scn" vs passive; we use the
# standardized comparison config shared by all five training scripts.
env = gym_interface.GymEnvironment(role="blue", versusAI="pass-agg", scenario="city-inf-5", saveReplay=False, actions19=False, ai="gym", verbose=False, scenarioSeed=4025, scenarioCycle=0)
# Raw score delta as reward; see train_cnn_sbl3.py for why
server.getGymAI().rewart_class = RawRewArt

model = PPO('MlpPolicy', env, verbose=1)
eval_callback = EvalCallback(env, best_model_save_path=str(LOG_DIR), log_path=str(LOG_DIR),
                             eval_freq=25000, n_eval_episodes=20, deterministic=True, render=False)
model.learn(total_timesteps=500000, log_interval=100, callback=eval_callback)

model.save(str(MODELS_DIR / "2_mlp_ppo"))

print(f'eval results: {evaluate_policy(model, model.get_env(), n_eval_episodes=10)}')

N = 10
obs, info = env.reset()
#print('initial obs')
#print(obs)
for episode in range(N):
    obs, info = env.reset()
    done = False
    pos_reward_counter = 0
    total_reward = 0
    max_reward = float('-inf')
    step_counter = 0
    while not done:
        step_counter += 1
        action, _states = model.predict(obs)
        obs, rewards, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        #print(f'action {action} reward {rewards} done {done} obs')
        #print(obs)
        total_reward += rewards
        if rewards > max_reward:
            max_reward = rewards
        if rewards > 0:
            pos_reward_counter += 1
    print(f"Episode {episode + 1}: Total reward: {total_reward}  Max reward: {max_reward} Pos rewards: {pos_reward_counter} Steps: {step_counter}")
 
