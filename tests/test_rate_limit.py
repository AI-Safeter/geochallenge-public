"""Per-host request spacing shared by the Commons/Wikidata clients."""
import unittest
from unittest import mock


class TestRateLimit(unittest.TestCase):
    def test_slots_are_spaced_per_host_and_hosts_are_independent(self):
        from geochallenge import util
        slept = []
        with mock.patch.object(util, "_next_slot", {}), \
                mock.patch.object(util.time, "time", return_value=100.0), \
                mock.patch.object(util.time, "sleep", side_effect=slept.append):
            for _ in range(3):
                util._rate_limit("https://commons.wikimedia.org/w/api.php", 1.0)
            util._rate_limit("https://upload.wikimedia.org/x.jpg", 1.0)
        self.assertEqual(slept, [1.0, 2.0])  # 1st request at once, then 1 s apart; other host free


if __name__ == "__main__":
    unittest.main()
