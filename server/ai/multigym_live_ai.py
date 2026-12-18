import numpy as np

import observation
from ai import multigym_ai


class AI(multigym_ai.AI):
    def __init__(self, role, kwargs={}):
        super().__init__(role, kwargs)
        self.last_status = None

    def updateLocalState(self, obs):
        self.last_status = obs["status"]
        super().updateLocalState(obs)

    def observation(self):
        mdat, udat = self.mapData, self.unitData
        st = self.last_status or {}
        owners = st.get("cityOwner", self.city_owners if hasattr(self, "city_owners") else {}) or {}
        phase = 1.0 - 0.9 ** st.get("phaseCount", 0)
        score = st.get("score", 0) / 1000.0
        f = observation.feature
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
        ]).astype(np.float32)
