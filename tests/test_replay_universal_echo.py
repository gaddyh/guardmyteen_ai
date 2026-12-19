import unittest
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.replay_universal_echo import (
    comparisons, match_exposure, final_pairs, open_output, read_final_baseline, PROMPTS,
)

class ReplayTest(unittest.TestCase):
    def test_match_only_unique_complete(self):
        rows = [{"security_id": "a", "significant_exposure": True},
                {"security_id": "b", "significant_exposure": False},
                {"security_id": "b", "significant_exposure": True},
                {"security_id": "d", "significant_exposure": None}]
        self.assertEqual(match_exposure(["a","b","c","d"],rows),
                          [("a",1,"matched"),("b",None,"ambiguous"),("c",None,"missing"),("d",None,"unresolved")])

    def test_pairs_do_not_treat_missing_as_negative(self):
        source = {"echo": 0, "old_u": 1, "old_u_error": None, "channel": "group"}
        result = {"decision": 1, "notification_type": "exposure", "type_consistent": 1}
        pairs = comparisons(source,result,None)
        self.assertEqual(pairs["Echo Security vs U Security"], (0,0))
        self.assertEqual(pairs["Echo any vs U any"], (None,1))
        self.assertEqual(pairs["Old U vs final U"], (1,1))
        pairs = comparisons(source,result,{"decision": 1})
        self.assertEqual(pairs["Echo any vs U any"], (1,1))
        self.assertEqual(pairs["Echo Exposure vs U Exposure"], (1,1))
        result["type_consistent"] = 0
        self.assertEqual(comparisons(source,result,None)["Echo Security vs U Security"], (0,None))

    def test_candidate_prompt_cache_and_read_only_previous_final(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "final.sqlite"
            db = open_output(path, "source", "model")
            with db:
                db.execute("INSERT INTO results(id,decision,notification_type,type_consistent) VALUES (?,?,?,?)",
                           ("a", 1, "exposure", 1))
                db.execute("INSERT INTO exposure VALUES (?,?,?)", ("a", 1, "matched"))
            db.close()
            original = path.read_bytes()
            rows = [{"id": "a", "channel": "group"}]
            previous, exposure = read_final_baseline(path, "source", "model", rows)
            self.assertEqual(exposure, [("a", 1, "matched")])
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(ValueError):
                read_final_baseline(path, "other-source", "model", rows)
            candidate = {"decision": 0, "type_consistent": 1, "notification_type": None}
            pairs = final_pairs(previous["a"], candidate)
            self.assertEqual(pairs["Previous final U vs candidate any"], (1, 0))
            self.assertEqual(pairs["Previous final U vs candidate Exposure"], (1, 0))
            self.assertEqual(final_pairs(previous["a"], {"error": "ProviderError"})[
                "Previous final U vs candidate any"], (1, None))
            digest = hashlib.sha256(PROMPTS["intent-general"].encode()).hexdigest()
            new_path = Path(tmp) / "intent.sqlite"
            candidate_db = open_output(new_path, "source", "model", digest)
            self.assertEqual(dict(candidate_db.execute("SELECT key,value FROM meta"))["prompt_sha"], digest)
            candidate_db.close()
            with self.assertRaises(ValueError):
                read_final_baseline(new_path, "source", "model", rows)
