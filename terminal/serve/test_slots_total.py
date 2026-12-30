"""Several requests at once in an engine that runs all of them in slots (pipe_slots=1): /metrics adds the slots up (live.total),
and app.js shows one line per busy slot."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from serve.server import note_slot_progress, slots_total

APP = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
WRITING = {"slot": 0, "state": "decoding", "prompt_tokens": 1000, "reused": 900, "generated": 50, "tok_s": 40.0}
READING = {"slot": 2, "state": "reading", "prompt_tokens": 8000, "prompt_read": 5000, "reused": 1000, "generated": 0,
           "tok_s": None, "prefill_tok_s": 4000.0}
IDLE = {"slot": 1, "state": "idle", "held_tokens": 0}


def function_source(name):
    return re.search(rf"^function {name}\(.*?^}}", APP, re.S | re.M).group(0)


class SlotsTotal(unittest.TestCase):
    def test_progress_line(self):
        live = {"prompt_tokens": 10}
        note_slot_progress(live, "BPP 3 5000 8000 1000.0 1000")
        self.assertEqual(live, {"prompt_tokens": 10, "prompt_read": 5000, "prompt_total": 8000, "reused": 1000, "prefill_tok_s": 4000.0})
        note_slot_progress(live, "BPP 3 1000 8000 0.0 1000")          # nothing read yet: no speed
        self.assertIsNone(live["prefill_tok_s"])
        before = dict(live)
        note_slot_progress(live, "BPP 3 x")
        self.assertEqual(live, before)

    def test_added_up(self):
        self.assertEqual(slots_total([WRITING, IDLE, READING, {**WRITING, "slot": 3}]),
                         {"writing": 2, "reading": 1, "generated": 100, "prompt_tokens": 10000, "reused": 2800,
                          "reading_done": 5000, "reading_of": 8000, "prefill_tok_s": 4000.0})
        self.assertEqual(slots_total([IDLE])["writing"], 0)
        self.assertIsNone(slots_total([IDLE])["prefill_tok_s"])

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_page(self):
        slots = [WRITING, IDLE, READING]
        live = {"state": "generating", "slots": slots, "total": slots_total(slots), "tok_s": 40, "tok_s_window_s": 2, "parallel": 3}
        js = ("const fmt = (n, d = 0) => Number(n).toFixed(d), kfmt = (n) => String(n), prefillOf = () => 1;\n"
              + "\n".join(function_source(n) for n in ("slotRows", "contextParts", "monitorRates"))
              + f"\nconst live = {json.dumps(live)};"
              + "console.log(JSON.stringify([slotRows(live, 100000), contextParts(live, {max_context: 100000}, null, 'generating'),"
              + "monitorRates(live, null, null), slotRows({slots: live.slots}, 1)]))")
        rows, ctx, rates, old = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(rows["rows"], [["Slot 0", "Writing", "1050 (1%) context", "50 tokens", "40.0 tok/s"],
                                        ["Slot 2", "Reading", "8000 (8%) context", "63% read", "4000 tok/s"]])
        self.assertIn("1 of 3 slots free", rows["note"])
        self.assertEqual((ctx["ctx"], ctx["cached"], ctx["read"], ctx["answer"]), (300000, 1900, 4100, 50))
        self.assertEqual((rates["speed"], rates["prefill"], rates["prefillLabel"]), (40, 4000, "Prefill now"))
        self.assertIsNone(old)                                         # other engines: the page as before


if __name__ == "__main__":
    unittest.main()
