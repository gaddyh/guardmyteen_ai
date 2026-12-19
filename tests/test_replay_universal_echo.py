import unittest
from experiments.replay_universal_echo import comparisons, match_exposure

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
