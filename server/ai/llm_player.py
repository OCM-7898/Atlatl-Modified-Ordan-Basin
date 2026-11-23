"""
LLM player: an Atlatl AI that asks a language model for orders once per turn.

Two modes (kwargs["mode"]):
  behavior  The LLM assigns every own unit a posture, "pass" (defend: head for the nearest city) or
            "agg" (attack: head for enemies and cities). Each unit is then moved by the pass-agg rule
            with its own posture, so the LLM is the high-level planner and the script the low level.
  direct    The LLM picks each unit's action from the legal options listed in the prompt:
            move to a hex, fire at an enemy in range, or hold. Orders are executed in the given order;
            an order that has become illegal by its turn (e.g. destination now occupied) is skipped.

The model is reached through an OpenAI-compatible chat endpoint (e.g. a vLLM server), using only the
standard library. One request per turn. If the request fails or the reply cannot be parsed, the turn
falls back to the pass-agg script (counted as a fallback) so a bad reply never stalls the game.

API key (hosted endpoints): environment variable LLM_API_KEY (or OPENAI_API_KEY), sent as a Bearer token.
Memory (kwargs["memory_turns"] = N, 0 = off): each prompt also lists the player's last N turns: the plan it
wrote, the orders it gave, and what happened by the start of the next turn (strength lost and units destroyed
on each side, cities that changed hands, score change), i.e. what a human player would remember.

kwargs: mode, endpoint (".../v1"), model, temperature, max_tokens, reasoning_effort, timeout, memory_turns,
        log_path (JSONL: one line per turn with prompt, reply, reasoning, parsed orders, latency),
        result_path (JSON written at the end of the game).
"""
import json
import os
import random
import re
import time
import urllib.request

import unit
import status
from ai import pass_agg

RULES = """You are commanding the {side} side in Atlatl, a turn-based hex wargame (12x12 map, Ordan Basin scenario).
Rules that matter:
- Each turn, every one of your units may do ONE thing: move, fire at an enemy in range, or hold.
- Weapon range: infantry, mechinf and armor 1 hex; artillery 2 hexes. Firing damages the target;
  combat is deterministic given the units involved.
- Strength is out of 100. A unit whose strength falls below 50 becomes ineffective and is removed.
- One unit per hex. Movement depends on unit type and terrain (clear, rough, marsh, urban; water is impassable).
- There are 7 cities. At the end of every phase, each city held is worth {city_pts:g} points to its owner.
  A city is captured by moving a unit onto it.
- Every point of strength lost costs its side 1 point; every point the enemy loses gains you 1 point.
- The game lasts {max_phases} phases ({max_turns} turns per side). Your goal: finish with the highest score
  for your side (score is shown from your side: positive is good for you).

{terrain_map}"""

TERRAIN_LETTER = {"clear": "c", "rough": "r", "marsh": "m", "urban": "U", "water": "w"}

BEHAVIOR_TASK = """Assign a posture to EVERY one of your effective units for this turn:
- "pass" = defend: fire at an enemy if one is in range, otherwise move toward the nearest city.
- "agg"  = attack: fire at an enemy if one is in range, otherwise move toward enemy units and cities.
Reply with ONLY a JSON object, no other text:
{"plan": "<one short sentence>", "orders": {"<unit id>": "pass" or "agg", ...}}"""

DIRECT_TASK = """Give an order to EVERY one of your effective units for this turn, choosing ONLY from its listed options:
- {"unit": "<id>", "action": "move", "target": "<hex id from its moves list>"}
- {"unit": "<id>", "action": "fire", "target": "<enemy id from its fire list>"}
- {"unit": "<id>", "action": "hold"}
Orders are carried out in the order you list them (a unit that moves away frees its hex for a later unit).
Reply with ONLY a JSON object, no other text:
{"plan": "<one short sentence>", "orders": [ ... ]}"""


class LLMUnavailable(RuntimeError):
    """The model server could not be reached (after retries). The game is abandoned rather than finished by
    the fallback script, so a dead server never shows up as pass-agg results."""


TRANSIENT_HTTP = {429, 500, 502, 503, 504}
RETRY_WAITS = [5, 10, 20, 40, 60]   # seconds between attempts (~2 min in total)


def _short_id(u):
    # faction letter + brigade number from the long name, e.g. "11 ORD MECH BDE/..." -> B11 (unique in Ordan Basin)
    return f"{u.faction[0].upper()}{u.longName.split()[0]}"


class AI(pass_agg.AI):
    def __init__(self, role, kwargs={}):
        super().__init__(role, {})            # per-unit postures, not a fixed pass/agg mode
        self.llm_mode = kwargs.get("mode", "behavior")
        self.endpoint = kwargs.get("endpoint", "http://localhost:8000/v1").rstrip("/")
        self.model = kwargs.get("model")
        self.temperature = kwargs.get("temperature", 0.7)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.reasoning_effort = kwargs.get("reasoning_effort", "low")
        self.timeout = kwargs.get("timeout", 300)
        self.log_path = kwargs.get("log_path")
        self.result_path = kwargs.get("result_path")
        self.use_schema = True                # switched off if the server rejects response_format
        self.dropped = set()                  # request fields the server rejected (e.g. temperature on OpenAI reasoning models)
        self.stats = dict(calls=0, fallbacks=0, illegal_orders=0, latency_s=0.0,
                          prompt_tokens=0, completion_tokens=0)
        self.turn_phase = None
        self.memory_turns = int(kwargs.get("memory_turns", 0) or 0)
        self.history = []                     # one entry per own turn: phase, plan, orders, board snapshot, events

    # ------------------------------------------------------------------ state description
    def terrain_map(self):
        """The map's terrain as a letter grid, built once from the map JSON (same text every turn)."""
        if getattr(self, "_terrain_map", None) is None:
            hexes = self.mapData.hexIndex.values()
            w = max(h.x_offset for h in hexes) + 1
            h_ = max(h.y_offset for h in hexes) + 1
            grid = [["." for _ in range(w)] for _ in range(h_)]
            for hx in hexes:
                grid[hx.y_offset][hx.x_offset] = TERRAIN_LETTER.get(hx.terrain, "?")
            rows = [f"  y={y:<2} " + " ".join(f"{c:>2}" for c in grid[y]) for y in range(h_)]
            self._terrain_map = "\n".join([
                f"Terrain map: hex id is hex-x-y, columns x = 0..{w - 1} left to right, rows y = 0..{h_ - 1} top to bottom.",
                "Odd columns sit half a hex lower, so the 6 neighbours of hex-x-y are hex-x-(y-1) and hex-x-(y+1), plus",
                "for even x: hex-(x-1)-(y-1), hex-(x-1)-y, hex-(x+1)-(y-1), hex-(x+1)-y;",
                "for odd x:  hex-(x-1)-y, hex-(x-1)-(y+1), hex-(x+1)-y, hex-(x+1)-(y+1).",
                "Letters: c clear, r rough, m marsh, w water (impassable), U urban = city.",
                "  x=   " + " ".join(f"{x:>2}" for x in range(w))] + rows)
        return self._terrain_map

    def _units(self, faction):
        return [u for u in self.unitData.units() if u.faction == faction and not u.ineffective and u.hex]

    def describe(self, obs):
        """What a human player sees in the browser: the map, every unit (type, strength, hex), city owners,
        phase and score, and for each own unit the move and fire targets the UI highlights when it is
        clicked. Nothing the UI does not show (no distances or other derived hints)."""
        own, opp = self.role, ("red" if self.role == "blue" else "blue")
        sign = 1 if own == "blue" else -1
        p = self.param["score"]
        max_phases, phase = p["maxPhases"], obs["status"]["phaseCount"]
        n_cities = len(self.statusData.ownerD)
        lines = [f"Phase {phase} of {max_phases}. Score (your side): {sign * obs['status']['score']:.1f}.",
                 "", "Cities (hex: owner):"]
        for c, owner in self.statusData.ownerD.items():
            who = "you" if owner == own else ("enemy" if owner == opp else "neutral")
            lines.append(f"  {c}: {who}")
        lines += ["", "Enemy units (id, type, strength, hex):"]
        for u in self._units(opp):
            lines.append(f"  {_short_id(u)} {u.type} {u.currentStrength:g} at {u.hex.id} ({u.hex.terrain})")
        lines += ["", "Your units (id, type, strength, hex), with the targets the game highlights for each:"]
        self.options = {}
        for u in self._units(own):
            fire = [_short_id(t) for t in u.findFireTargets(self.unitData)] if u.canMove else []
            moves = u.findMoveTargets(self.mapData, self.unitData) if u.canMove else []
            self.options[_short_id(u)] = dict(unit=u, moves={h.id: h for h in moves}, fire=set(fire))
            lines.append(f"  {_short_id(u)} {u.type} {u.currentStrength:g} at {u.hex.id} ({u.hex.terrain})"
                         f"\n      fire: [{', '.join(fire)}]"
                         f"\n      moves: [{', '.join(f'{h.id}({h.terrain})' for h in moves)}]")
        if self.memory_turns and self.history:
            lines += ["", self.memory_text()]
        system = RULES.format(side=own.upper(), city_pts=p["cityScore"] / max(1, n_cities),
                              max_phases=max_phases, max_turns=max_phases // 2, terrain_map=self.terrain_map())
        task = DIRECT_TASK if self.llm_mode == "direct" else BEHAVIOR_TASK
        return system, "\n".join(lines) + "\n\n" + task

    # ------------------------------------------------------------------ memory
    def snapshot(self, obs):
        own = self.role
        sign = 1 if own == "blue" else -1
        units = {_short_id(u): (u.faction == own, u.currentStrength, u.ineffective or not u.hex)
                 for u in self.unitData.units()}
        return dict(units=units, cities=dict(self.statusData.ownerD), score=sign * obs["status"]["score"])

    def events(self, old, new):
        """What changed between two of the player's turns (its own moves and the enemy's reply)."""
        own = self.role
        out = []
        for mine, who in ((True, "Your"), (False, "Enemy")):
            hit, lost = [], []
            for uid, (is_own, s1, gone1) in new["units"].items():
                if is_own != mine or uid not in old["units"]:
                    continue
                _, s0, gone0 = old["units"][uid]
                if gone1 and not gone0:
                    lost.append(uid)
                elif s1 < s0:
                    hit.append(f"{uid} {s0:.1f}->{s1:.1f}".replace(".0", ""))
            out.append(f"{who} units damaged: {', '.join(hit) or 'none'}; destroyed: {', '.join(lost) or 'none'}.")
        name = lambda o: "you" if o == own else ("neutral" if o not in ("blue", "red") else "enemy")
        flips = [f"{c} {name(old['cities'].get(c))}->{name(o)}" for c, o in new["cities"].items()
                 if old["cities"].get(c) != o]
        out.append(f"Cities changed hands: {', '.join(flips) or 'none'}. Score change: {new['score'] - old['score']:+.1f}.")
        return " ".join(out)

    def memory_text(self):
        lines = [f"Your last {min(self.memory_turns, len(self.history))} turn(s), oldest first "
                 "(your plan, your orders, then what happened until now / until your next turn):"]
        for h in self.history[-self.memory_turns:]:
            lines.append(f"  Phase {h['phase']}: plan: {h['plan'] or '(none)'}")
            lines.append(f"    orders: {h['orders']}")
            lines.append(f"    result: {h.get('events', '(not known yet)')}")
        return "\n".join(lines)

    @staticmethod
    def orders_text(orders):
        if isinstance(orders, dict):   # behavior: group unit ids by posture
            return "; ".join(f"{p}: {' '.join(k for k, v in orders.items() if v == p)}"
                             for p in ("agg", "pass") if p in orders.values()) or "(none)"
        if isinstance(orders, list):
            return ", ".join(f"{o.get('unit')} {o.get('action')}" + (f" {o['target']}" if o.get("target") else "")
                             for o in orders if isinstance(o, dict)) or "(none)"
        return "(no usable orders; the script played this turn)"

    # ------------------------------------------------------------------ LLM call
    def _schema(self, ids):
        if self.llm_mode == "direct":
            order = {"type": "object", "properties": {
                "unit": {"type": "string", "enum": ids},
                "action": {"type": "string", "enum": ["move", "fire", "hold"]},
                "target": {"type": "string"}}, "required": ["unit", "action"]}
            orders = {"type": "array", "items": order}
        else:
            orders = {"type": "object", "properties": {i: {"type": "string", "enum": ["pass", "agg"]} for i in ids},
                      "required": ids}
        return {"type": "object", "properties": {"plan": {"type": "string"}, "orders": orders},
                "required": ["plan", "orders"]}

    def ask(self, system, user, ids):
        body = dict(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    seed=random.randrange(2 ** 31))
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.use_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "orders", "schema": self._schema(ids)}}
        if "max_tokens" in self.dropped:      # newer OpenAI models only accept max_completion_tokens
            body["max_completion_tokens"] = body.pop("max_tokens")
        for k in self.dropped - {"max_tokens"}:
            body.pop(k, None)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if key:   # hosted APIs; never stored in logs or config
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(self.endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers)
        try:
            out = self._post(req)
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise LLMUnavailable(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
            # Rejected request: drop (or rename) the field the error names and retry, remembering it.
            err = e.read().decode(errors="replace")
            bad = next((k for k in ("temperature", "max_tokens", "seed", "reasoning_effort") if k in err
                        and k in body and k not in self.dropped), None)
            if bad:
                self.dropped.add(bad)
            elif self.use_schema:   # no structured outputs: ask for JSON in plain text
                self.use_schema = False
            else:
                raise RuntimeError(f"HTTP 400: {err[:500]}")
            return self.ask(system, user, ids)
        msg = out["choices"][0]["message"]
        usage = out.get("usage") or {}
        self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
        return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""

    def _post(self, req):
        """POST with retries on connection errors, timeouts, rate limits and server errors."""
        last = None
        for wait in RETRY_WAITS + [None]:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code not in TRANSIENT_HTTP:
                    raise
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            if wait is None:
                break
            time.sleep(wait)
        raise LLMUnavailable(f"model unreachable after {len(RETRY_WAITS) + 1} attempts: {last!r}")

    @staticmethod
    def parse(text):
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)   # JSON wrapped in prose or code fences
            return json.loads(m.group(0)) if m else None

    def plan_turn(self, obs):
        self.postures, self.queue, self.fallback = {}, [], False
        ids = [_short_id(u) for u in self._units(self.role)]
        if not ids:   # nothing left to command (and an empty unit list would be an invalid schema)
            return
        snap = self.snapshot(obs) if self.memory_turns else None
        if snap and self.history:   # fill in what happened since the previous turn
            self.history[-1]["events"] = self.events(self.history[-1]["snap"], snap)
        system, user = self.describe(obs)
        t0 = time.time()
        reply, reasoning, error, orders, plan = "", "", None, None, ""
        try:
            reply, reasoning = self.ask(system, user, ids)
            parsed = self.parse(reply)
            orders = parsed.get("orders") if isinstance(parsed, dict) else None
            plan = str(parsed.get("plan") or "") if isinstance(parsed, dict) else ""
        except LLMUnavailable as e:
            # Abandon the game: exit this game process without a result file, so the runner reports it as
            # failed and a rerun plays it again. (An exception here could be swallowed by the server loop.)
            if self.log_path:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(dict(phase=obs["status"]["phaseCount"], abandoned=repr(e))) + "\n")
            print(f"LLM unavailable, abandoning game: {e!r}", flush=True)
            os._exit(3)
        except Exception as e:   # the model answered, but not with usable orders
            error = repr(e)
        dt = time.time() - t0
        self.stats["calls"] += 1
        self.stats["latency_s"] += dt
        if self.llm_mode == "direct" and isinstance(orders, list):
            self.queue = [o for o in orders if isinstance(o, dict)]
        elif self.llm_mode == "behavior" and isinstance(orders, dict):
            self.postures = {k: v for k, v in orders.items() if v in ("pass", "agg")}
        else:
            self.fallback = True
            self.stats["fallbacks"] += 1
        if snap:
            self.history.append(dict(phase=obs["status"]["phaseCount"], plan=plan[:300],
                                     orders=self.orders_text(None if self.fallback else orders), snap=snap))
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(dict(phase=obs["status"]["phaseCount"], latency_s=round(dt, 2),
                                        fallback=self.fallback, error=error, prompt=user, reply=reply,
                                        reasoning=reasoning, orders=orders)) + "\n")

    # ------------------------------------------------------------------ executing orders
    def posture_for(self, u):
        return {"pass": "defense", "agg": "attack"}.get(self.postures.get(_short_id(u)), self.default_posture)

    def behavior_action(self):
        """pass-agg's takeBestAction with a posture per unit instead of one for the whole side."""
        for unt in self.unitData.units():
            if unt.faction != self.role or not unt.canMove or unt.ineffective:
                continue
            targets = unt.findFireTargets(self.unitData)
            if targets:
                return {"type": "action", "action": {"type": "fire", "source": unt.uniqueId,
                                                     "target": random.choice(targets).uniqueId}}
            posture = self.posture_for(unt)

            def score(h):
                d_enemy = self.euclideanDistanceToOpfor(unt, h)
                d_city = self.euclideanDistanceToCities(unt, h)
                s = d_enemy if posture == "attack" and d_enemy < float("inf") else float("inf")
                if d_city < float("inf"):
                    s = d_city if s == float("inf") else s + d_city
                return s
            here = score(unt.hex)
            moves = unt.findMoveTargets(self.mapData, self.unitData)
            if moves:
                best = min(moves, key=score)
                if score(best) < here:
                    return {"type": "action", "action": {"type": "move", "mover": unt.uniqueId,
                                                         "destination": best.id}}
        return {"type": "action", "action": {"type": "pass"}}

    def direct_action(self):
        while self.queue:
            o = self.queue.pop(0)
            opt = self.options.get(o.get("unit"))
            if not opt or not opt["unit"].canMove or opt["unit"].ineffective:
                continue
            u = opt["unit"]
            if o.get("action") == "move":
                legal = {h.id for h in u.findMoveTargets(self.mapData, self.unitData)}
                if o.get("target") in legal:
                    return {"type": "action", "action": {"type": "move", "mover": u.uniqueId,
                                                         "destination": o["target"]}}
            elif o.get("action") == "fire":
                legal = {_short_id(t): t for t in u.findFireTargets(self.unitData)}
                if o.get("target") in legal:
                    return {"type": "action", "action": {"type": "fire", "source": u.uniqueId,
                                                         "target": legal[o["target"]].uniqueId}}
            elif o.get("action") == "hold":
                continue
            self.stats["illegal_orders"] += 1
        return {"type": "action", "action": {"type": "pass"}}   # all orders done: end the turn

    def takeBestAction(self):
        if self.fallback:
            return super().takeBestAction()
        return self.direct_action() if self.llm_mode == "direct" else self.behavior_action()

    # ------------------------------------------------------------------ server protocol
    def process(self, message, response_fn=None):
        msgD = json.loads(message)
        if msgD["type"] == "observation":
            obs = msgD["observation"]
            st = obs["status"]
            if st["isTerminal"]:
                self.write_result(obs)
            elif st["onMove"] == self.role and st["setupMode"]:
                return json.dumps({"type": "action", "action": {"type": "pass"}})   # AI setup phase: keep the scenario's placement
            elif st["onMove"] == self.role:
                self.statusData = status.Status.fromPortable(st, self.param, self.mapData)
                for unitObs in obs["units"]:
                    un = self.unitData.unitIndex[unitObs["faction"] + " " + unitObs["longName"]]
                    un.partialObsUpdate(unitObs, self.unitData, self.mapData)
                if st["phaseCount"] != self.turn_phase:   # first action of a new turn: ask the LLM
                    self.turn_phase = st["phaseCount"]
                    self.default_posture = self.getPosture()   # pass-agg's own rule, for unlisted units
                    self.plan_turn(obs)
                return json.dumps(self.takeBestAction())
            return None
        return super().process(message, response_fn)

    def write_result(self, obs):
        if not self.result_path:
            return
        st = obs["status"]
        sign = 1 if self.role == "blue" else -1
        owners = list(st["cityOwner"].values())
        res = dict(role=self.role, mode=self.llm_mode, model=self.model, blue_score=st["score"],
                   own_score=sign * st["score"], phases=st["phaseCount"],
                   own_cities=owners.count(self.role), enemy_cities=owners.count("red" if self.role == "blue" else "blue"),
                   **self.stats)
        with open(self.result_path, "w") as f:
            json.dump(res, f)
