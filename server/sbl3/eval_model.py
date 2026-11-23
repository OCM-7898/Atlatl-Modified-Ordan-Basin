import sys
from pathlib import Path
SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))
import gym_interface
from stable_baselines3 import DQN

def run(model=None, n=30):
    env = gym_interface.GymEnvironment(
        role="blue", versusAI="pass-agg", scenario="city-inf-5",
        ai="gym18", actions19=False, scenarioSeed=4025, scenarioCycle=1)
    scores = []
    for _ in range(n):
        obs, _ = env.reset()
        done, info = False, {}
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(action)
        scores.append(info["score"])
    return sum(scores) / len(scores)

print("random blue :", run(None))
MODELS_DIR = SERVER_DIR.parent / "models"
for name in [MODELS_DIR / "model_save_1k", MODELS_DIR / "model_save_100k"]:
    print(name, ":", run(DQN.load(str(name))))