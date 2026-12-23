import unittest
import opponent_pool as pool


class SpeedTests(unittest.TestCase):
    def test_grouping(self):
        for count in range(1, 34):
            plan = list(pool.schedule(count, 2, .5, 0))
            for jobs in range(1, count+1):
                self.assertCountEqual(plan, pool.group_matches(plan, jobs))
