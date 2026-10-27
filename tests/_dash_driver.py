"""Drive Dash callbacks through the real `/_dash-update-component` endpoint, using
the output/input descriptions Dash itself publishes at `/_dash-dependencies` --
so a test never hand-builds (and gets wrong) a callback payload.

    drv = DashDriver(app)
    dep = drv.find("new-issues")                       # the callback that outputs new-issues.*
    out = drv.call(dep, {"new-name.value": "x", ...},  # values by "id.prop"
                   wildcards={"new-set": [({"kind": "new-set", "key": "trials"}, 5), ...]},
                   trigger="new-save.n_clicks")
    out["new-issues.children"]                          # outputs by "id.prop"
"""

from __future__ import annotations

import json
from typing import Any, cast


class DashDriver:
    def __init__(self, app) -> None:
        self.client = app.server.test_client()
        self.deps = self.client.get("/_dash-dependencies").get_json()

    def find(self, output_id: str, input_id: str | None = None) -> dict:
        """The callback whose outputs include component `output_id` (and, to tell apart
        several callbacks writing it, whose inputs include `input_id`)."""
        for d in self.deps:
            if input_id is not None and not any(i["id"] == input_id for i in d["inputs"]):
                continue
            outs = d["output"].strip(".").split("...") if d["output"].startswith("..") \
                else [d["output"]]
            if any(o.rsplit(".", 1)[0].split("@")[0] == output_id for o in outs):
                return d
        raise KeyError(f"no callback outputs {output_id!r}")

    @staticmethod
    def _is_wild(cid: str) -> dict | None:
        if cid.startswith("{"):
            parsed = json.loads(cid)
            if any(v == ["ALL"] for v in parsed.values()):
                return parsed
        return None

    def _spec(self, s: dict, values: dict, wildcards: dict) -> Any:
        cid, prop = s["id"], s["property"]
        wild = self._is_wild(cid)
        if wild is not None:
            return [{"id": i, "property": prop, "value": v} for i, v in wildcards[wild["kind"]]]
        return {"id": cid, "property": prop, "value": values.get(f"{cid}.{prop}")}

    def call(self, dep: dict, values: dict | None = None, *, wildcards: dict | None = None,
             trigger: str | None = None) -> dict[str, Any]:
        values, wildcards = dict(values or {}), wildcards or {}
        if trigger and trigger.endswith(".n_clicks") and trigger not in values:
            values[trigger] = 1  # "the button was clicked"
        inputs = [self._spec(i, values, wildcards) for i in dep["inputs"]]
        state = [self._spec(s, values, wildcards) for s in dep.get("state", [])]
        out_strs = dep["output"].strip(".").split("...") if dep["output"].startswith("..") \
            else [dep["output"]]
        outputs = []
        for o in out_strs:
            cid, prop = o.rsplit(".", 1)
            cid = cid.split("@")[0]
            wild = self._is_wild(cid)
            if wild is not None:
                outputs.append([{"id": i, "property": prop} for i, _ in wildcards[wild["kind"]]])
            else:
                outputs.append({"id": cid, "property": prop.split("@")[0]})
        first = cast(
            "dict[str, Any]",
            inputs[0][0] if isinstance(inputs[0], list) and inputs[0] else inputs[0])
        if trigger is None:
            fid = first["id"]
            if not isinstance(fid, str):
                fid = json.dumps(fid, separators=(",", ":"), sort_keys=True)
            trigger = f"{fid}.{first['property']}"
        multi = len(outputs) > 1 or dep["output"].startswith("..")
        body = {
            "output": dep["output"], "outputs": outputs if multi else outputs[0],
            "inputs": inputs, "state": state, "changedPropIds": [trigger],
        }
        r = self.client.post("/_dash-update-component", json=body)
        assert r.status_code == 200, r.get_data(as_text=True)[:500]
        resp = r.get_json()["response"]
        flat: dict[str, Any] = {}
        for cid, props in resp.items():
            for prop, v in props.items():
                flat[f"{cid}.{prop}"] = v
        return flat
