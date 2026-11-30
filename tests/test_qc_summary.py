import unittest

from scripts.qc_summary import count_sessions


class QualityControlTests(unittest.TestCase):
    def test_a_visit_can_count_in_two_categories(self):
        row = dict(participant="example", session=1, est_cycle_phase="M",
                   graph_final_decision="PASS WITH CAUTION", flag_a=1, flag_b=1)
        result = dict((name, total) for name, m, o, l, total
                      in count_sessions([row], ("flag_a", "flag_b")))
        self.assertEqual(result["All sessions"], 1)
        self.assertEqual(result["flag_a"] + result["flag_b"], 2)

    def test_duplicate_visit_is_rejected(self):
        row = dict(participant="example", session=1, est_cycle_phase="L",
                   graph_final_decision="PASS")
        with self.assertRaises(ValueError):
            count_sessions([row, row], ())
