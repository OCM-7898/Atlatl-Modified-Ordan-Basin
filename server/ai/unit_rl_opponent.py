"""
A trained per-unit posture model (ai/multigym_unit_ai.py, action 0 = pass, 1 = agg for one unit at a time)
playing as the OPPONENT of a gym agent, so two RL models can meet head to head.

Same observation, same unit order and same way of carrying a posture out as in the env the model was trained
in; a unit that holds is skipped and the next one is asked, and the turn ends after the last unit.
The model is not loaded here: the caller sets  ai.unit_rl_opponent.AI.model = <loaded SB3 model>  before the
environment is built (see sbl3/h2h_eval.py).
"""
from ai import multigym_ai, multigym_unit_ai
from ai.multigym_unit_ai import POSTURES


class AI(multigym_unit_ai.AI):
    model = None          # set by the caller
    counts = [0, 0]       # decisions answered pass / agg, over all games (for a sanity check)

    def __init__(self, role, kwargs={}):
        multigym_ai.AI.__init__(self, role, {"mode": "training", "subAIs": "[]"})
        self.mode = "production"   # multigym_ai.process then answers with moveMessage() instead of pausing
        self.last_status = None

    def moveMessage(self):
        while True:
            mover = self.nextMover()
            if mover is None:
                return {"type": "action", "action": {"type": "pass"}}
            action, _ = self.model.predict(self.observation(), deterministic=True)
            action = int(action)
            AI.counts[action] += 1
            self.attempted_moveD[mover.uniqueId] = True
            msg = self.unit_action(mover, POSTURES[action])
            if msg is not None:
                return msg
