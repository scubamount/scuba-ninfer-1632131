import unittest

class FrontierTests(unittest.TestCase):
    def test_binary_search_qualifies_upper_failure_and_stops_at_resolution(self):
        from tools.qualify_capacity import find_frontier
        calls=[]
        def trial(n): calls.append(n); return n<=147456
        self.assertEqual(find_frontier(trial,131072,262144,1024),147456)
        self.assertIn(148480,calls)
    def test_baseline_failure_is_reported_not_silently_lowered(self):
        from tools.qualify_capacity import find_frontier
        with self.assertRaisesRegex(RuntimeError,'baseline'):
            find_frontier(lambda n:False,131072,262144,1024)

if __name__=='__main__':unittest.main()
