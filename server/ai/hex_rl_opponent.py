import json
import random
import numpy as np
from ai.gym_ai_surrogate import AI18Fixed

N_ACTIONS = 19


class AI(AI18Fixed):
    model = None
    eps = 0.0
    counts = [0, 0]

    def __init__(self, role, kwargs={}):
        AI18Fixed.__init__(self, role, kwargs)

    def process(self, message, response_fn=None):
        result = AI18Fixed.process(self, message, response_fn)
        if result is None:
            return None
        if json.loads(result).get("type") != "gym-pause":
            return result
        if self.last_terminal:
            return None
        return json.dumps(self.decide())

    def legal(self):
        legal = np.zeros(N_ACTIONS, dtype=bool)
        legal[0] = True
        mover = self.nextMover()
        if mover is None or mover.hex is None:
            return legal
        moves = mover.findMoveTargets(self.mapData, self.unitData)
        fire_hexes = [f.hex for f in mover.findFireTargets(self.unitData)]
        hex = mover.hex
        offsets = self.oddXOffsets18 if hex.x_offset % 2 else self.evenXOffsets18
        for a in range(1, N_ACTIONS):
            d = offsets[a - 1]
            h = self.mapData.hexIndex.get(f"hex-{hex.x_offset + d[0]}-{hex.y_offset + d[1]}")
            legal[a] = h is not None and (h in moves or h in fire_hexes)
        return legal

    def decide(self):
        while True:
            if self.nextMover() is None:
                return {"type": "action", "action": {"type": "pass"}}
            legal = self.legal()
            if self.eps > 0 and random.random() < self.eps:
                action = int(random.choice(np.flatnonzero(legal)))
            else:
                obs = np.asarray(self.observation(), dtype=np.float32)
                ch = np.zeros(obs.shape[1:], dtype=np.float32)
                ch.flat[:N_ACTIONS] = legal
                obs = np.concatenate([obs, ch[None]], axis=0)
                action, _ = self.model.predict(obs, deterministic=True)
                action = int(action)
            AI.counts[action != 0] += 1
            msg = self.actionMessageDiscrete(action)
            if msg is not None:
                return msg
