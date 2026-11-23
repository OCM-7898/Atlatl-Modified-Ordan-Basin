"""
Per-unit posture version of multigym_ai: the RL agent picks pass or agg for ONE named unit at a time.

multigym_ai lets the agent pick which script (pass or agg) makes the next action, but the script then
chooses the unit itself, and the pass script ends the whole turn once it has no defensive move left.
Its observation is also built from the game's initial state, so the agent sees the starting board on
every step. Here:

  * each gym step is about the next own unit that has not acted this turn (list order);
  * action 0 = pass (defense: head for the nearest city), 1 = agg (attack: enemy + city distance);
  * that unit fires at a random target in range if it has one, else makes its posture's best move
    (the same scoring as pass_agg.takeBestAction and llm_player.behavior_action);
  * a unit with nothing to improve holds, and play moves on to the next unit; the turn ends after the
    last unit, never early;
  * the observation is the live board: multigym's 17 channels (observation.observation_np) built
    from the current units and status, plus an 18th channel marking the unit being decided.
"""
import random

import numpy as np

import map
import observation
from ai import multigym_ai

POSTURES = ("defense", "attack")   # action 0 = pass, 1 = agg
N_FEATURES = 18


class AI(multigym_ai.AI):
    def __init__(self, role, kwargs={}):
        super().__init__(role, kwargs)
        self.last_status = None

    def setSubAIs(self, subAIspecs):
        self.subAIs = []   # postures are carried out here, per unit

    def updateLocalState(self, obs):
        self.last_status = obs["status"]
        super().updateLocalState(obs)

    def nextMover(self):
        for un in self.unitData.units():
            if (un.faction == self.role and not self.attempted_moveD.get(un.uniqueId, True)
                    and not un.ineffective and un.canMove):
                return un
        return None

    # ---- pass_agg's distance scores, on this AI's own (live) unit data
    def dist_to_enemy(self, actor, hex):
        best = float("inf")
        for t in self.unitData.units():
            if t.faction == actor.faction or t.ineffective or not t.hex:
                continue
            best = min(best, map.gridDistance(hex.x_grid, hex.y_grid, t.hex.x_grid, t.hex.y_grid))
        return best

    def dist_to_cities(self, hex):
        best = float("inf")
        for city_id in (self.city_owners or {}):
            c = self.mapData.hexIndex[city_id]
            best = min(best, map.gridDistance(hex.x_grid, hex.y_grid, c.x_grid, c.y_grid))
        return best

    def unit_action(self, unt, posture):
        """The action this unit takes under this posture, or None to hold."""
        targets = unt.findFireTargets(self.unitData)
        if targets:
            return {"type": "action", "action": {"type": "fire", "source": unt.uniqueId,
                                                 "target": random.choice(targets).uniqueId}}

        def score(h):
            d_enemy = self.dist_to_enemy(unt, h)
            d_city = self.dist_to_cities(h)
            s = d_enemy if posture == "attack" and d_enemy < float("inf") else float("inf")
            if d_city < float("inf"):
                s = d_city if s == float("inf") else s + d_city
            return s
        moves = unt.findMoveTargets(self.mapData, self.unitData)
        if moves:
            best = min(moves, key=score)
            if score(best) < score(unt.hex):
                return {"type": "action", "action": {"type": "move", "mover": unt.uniqueId,
                                                     "destination": best.id}}
        return None

    def actionMessageDiscrete(self, action):
        mover = self.nextMover()
        if mover is None:
            return {"type": "action", "action": {"type": "pass"}}
        self.attempted_moveD[mover.uniqueId] = True
        msg = self.unit_action(mover, POSTURES[int(action)])
        return msg if msg is not None else self.noneOrEndMove()   # hold: next unit, or end of turn

    def observation(self):
        mdat, udat = self.mapData, self.unitData
        st = self.last_status or {}
        owners = st.get("cityOwner", self.city_owners if hasattr(self, "city_owners") else {}) or {}
        phase = 1.0 - 0.9 ** st.get("phaseCount", 0)
        score = st.get("score", 0) / 1000.0
        f = observation.feature
        mover = self.nextMover()
        mover_id = mover.uniqueId if mover else None
        return np.stack([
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
