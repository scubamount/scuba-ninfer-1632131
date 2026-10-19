"""Offline preregistration and promotion tests; no model output is executed."""
import importlib
import importlib.util
import unittest


class ManifestTests(unittest.TestCase):
    def test_manifest_has_disjoint_deterministic_partitions(self):
        self.assertIsNotNone(importlib.util.find_spec('local_provider.performance'),
                             'The pure performance helper must exist')
        performance = importlib.import_module('local_provider.performance')
        manifest = performance.make_manifest()
        self.assertEqual(manifest, performance.make_manifest())
        fixtures = manifest['fixtures']
        self.assertEqual(len(fixtures), 20)
        self.assertEqual(len({f['id'] for f in fixtures}), 20)
        self.assertEqual(len({f['prompt'] for f in fixtures}), 20)
        classes = {'novel_code', 'exact_edit', 'structured', 'dependent_tool', 'reasoning'}
        for partition in ('tuning', 'heldout'):
            for task_class in classes:
                self.assertEqual(sum(f['partition'] == partition and f['class'] == task_class
                                     for f in fixtures), 2)
        self.assertEqual(manifest['pairs_per_fixture'], 3)

    def test_fixtures_have_positive_task_specific_oracles(self):
        manifest = importlib.import_module('local_provider.performance').make_manifest()
        self.assertIn('retry_limit', manifest)
        self.assertEqual(manifest['retry_limit'], 0)
        for fixture in manifest['fixtures']:
            self.assertGreater(fixture['timeout_s'], 0)
            self.assertGreater(fixture['max_tokens'], 0)
            oracle = fixture['oracle']
            if fixture['class'] == 'novel_code':
                self.assertEqual(oracle['kind'], 'python_function')
                self.assertEqual(oracle['function'], 'select_values')
                self.assertIn('def select_values', fixture['prompt'])
                self.assertGreaterEqual(len(oracle['cases']), 3)
                self.assertTrue(any(case['expected'] for case in oracle['cases']))
            elif fixture['class'] == 'exact_edit':
                self.assertEqual(oracle['kind'], 'exact_text')
                self.assertIn('\r\n', oracle['expected'])
                self.assertIn('café', oracle['expected'])
                self.assertIn(fixture['source'], fixture['prompt'])
            elif fixture['class'] == 'dependent_tool':
                self.assertEqual(oracle['kind'], 'dependent_tool')
                self.assertIn('tool', fixture)
                self.assertIn('tool_result', fixture)
                self.assertIn('expected_call', oracle)
                self.assertIsInstance(oracle['expected'], dict)
            else:
                self.assertEqual(oracle['kind'], 'json')
                self.assertIsInstance(oracle['expected'], dict)


class PromotionTests(unittest.TestCase):
    def rows(self, candidate_s=8.0):
        performance = importlib.import_module('local_provider.performance')
        return [
            {'fixture': fixture['id'], 'class': fixture['class'], 'arm': arm,
             'repeat': repeat, 'passed': True, 'status': 'ok',
             'wall_s': 10.0 if arm == 'baseline' else candidate_s,
             'timeout_s': fixture['timeout_s'],
             'gates': {'transport': True, 'terminal': True, 'resource': True,
                       'dependent_tool': True}}
            for fixture in performance.make_manifest()['fixtures']
            if fixture['partition'] == 'heldout'
            for repeat in (1, 2, 3) for arm in ('baseline', 'candidate')
        ]

    def score(self, rows):
        performance = importlib.import_module('local_provider.performance')
        self.assertTrue(hasattr(performance, 'score_promotion'), 'Scoring API must exist')
        return performance.score_promotion(rows)

    def test_complete_fast_confirmation_promotes_with_full_denominators(self):
        result = self.score(self.rows())
        self.assertEqual(result['decision'], 'promote')
        self.assertEqual(result['reasons'], [])
        self.assertEqual(result['attempts'], 60)
        self.assertEqual(result['pairs'], 30)
        self.assertEqual(result['expected_attempts'], 60)
        self.assertAlmostEqual(result['median_class_ratio'], 0.8)
        self.assertEqual(len(result['fixtures']), 10)
        for summary in result['classes'].values():
            self.assertEqual(summary['candidate']['attempted'], 6)
            self.assertEqual(summary['baseline']['passed'], 6)
            self.assertEqual(summary['candidate']['failed'], 0)
            self.assertEqual(summary['candidate']['charged_median_s'], 8)
            self.assertEqual(summary['candidate']['successful_wall_median_s'], 8)
    def test_observed_variability_blocks_apparent_median_speedup(self):
        rows=self.rows()
        for row in rows:
            if row['arm']=='baseline':row['wall_s']={1:1.0,2:100.0,3:10.0}[row['repeat']]
        result=self.score(rows)
        self.assertEqual(result['decision'],'inconclusive')
        self.assertIn('speedup_within_observed_variability',result['reasons'])

    def test_speed_thresholds_are_class_balanced_and_inclusive(self):
        cases = [([9.0] * 5, 'promote', None),
                 ([9.01] * 5, 'reject', 'insufficient_speedup'),
                 ([2, 2, 2, 2, 10.5], 'promote', None),
                 ([2, 2, 2, 2, 10.51], 'reject', 'class_slowdown')]
        classes = importlib.import_module('local_provider.performance').TASK_CLASSES
        for times, decision, reason in cases:
            with self.subTest(times=times):
                rows = self.rows()
                for row in rows:
                    if row['arm'] == 'candidate':
                        row['wall_s'] = times[classes.index(row['class'])]
                result = self.score(rows)
                self.assertEqual(result['decision'], decision)
                if reason:
                    self.assertIn(reason, result['reasons'])
    def test_promotion_requires_exact_registered_coverage(self):
        mutations = {
            'missing_records': lambda rows: rows[:-1],
            'duplicate_record': lambda rows: rows + [dict(rows[0])],
            'unregistered_fixture': lambda rows: [dict(rows[0], fixture='tuning.novel_code.1')] + rows[1:],
            'class_mismatch': lambda rows: [dict(rows[0], **{'class': 'reasoning'})] + rows[1:],
            'invalid_identity': lambda rows: [dict(rows[0], repeat=4)] + rows[1:],
        }
        for reason, mutate in mutations.items():
            with self.subTest(reason=reason):
                rows = mutate(self.rows())
                result = self.score(rows)
                self.assertEqual(result['decision'], 'inconclusive')
                self.assertIn(reason, result['reasons'])
                self.assertEqual(result['attempts'], len(rows))
                self.assertEqual(result['expected_attempts'], 60)
        empty = self.score([])
        self.assertEqual(empty['decision'], 'inconclusive')
        self.assertEqual(empty['pairs'], 0)
        self.assertEqual(empty['classes']['novel_code']['candidate']['expected_attempts'], 6)
        self.assertIsNone(empty['median_class_ratio'])
    def test_failures_keep_denominators_and_charge_full_timeout(self):
        for status in ('ok', 'timeout', 'truncated', 'cancelled', 'error'):
            with self.subTest(status=status):
                rows = self.rows()
                for row in rows:
                    if row['arm'] == 'candidate' and row['repeat'] == 1:
                        row.update(passed=status != 'ok', status=status, wall_s=0.01)
                result = self.score(rows)
                self.assertEqual(result['decision'], 'reject')
                self.assertIn('fixture_success_regression', result['reasons'])
                self.assertEqual(result['attempts'], 60)
                for summary in result['fixtures'].values():
                    arm = summary['candidate']
                    self.assertEqual((arm['attempted'], arm['passed'], arm['failed']), (3, 2, 1))
                    self.assertEqual(arm['charged_total_s'], 136)
                    self.assertEqual(arm['successful_wall_median_s'], 8)
                self.assertEqual(result['classes']['novel_code']['candidate']['failed'], 2)
        rows = self.rows()
        for row in rows:
            if row['repeat'] == 1:
                row.update(passed=False, wall_s=0.01)
        result = self.score(rows)
        # Equal failures preserve denominators but their timeout variance still
        # exceeds this apparent median benefit under the preregistered guard.
        self.assertEqual(result['decision'], 'inconclusive')
        self.assertIn('speedup_within_observed_variability',result['reasons'])
        self.assertEqual(result['fixtures']['heldout.novel_code.1']['baseline']['charged_total_s'], 140)
    def test_mandatory_gates_block_even_when_success_counts_match(self):
        for arm in ('baseline', 'candidate'):
            for gate in ('transport', 'terminal', 'resource', 'dependent_tool'):
                with self.subTest(arm=arm, gate=gate):
                    rows = self.rows()
                    target = next(r for r in rows if r['arm'] == arm and r['class'] == 'dependent_tool')
                    target['gates'][gate] = False
                    result = self.score(rows)
                    self.assertEqual(result['decision'], 'reject')
                    self.assertIn(arm + '_mandatory_failure', result['reasons'])
                    summary = result['fixtures'][target['fixture']][arm]
                    self.assertEqual(summary['failed'], 1)
                    self.assertEqual(summary['charged_total_s'], 120 + (20 if arm == 'baseline' else 16))
        rows = self.rows()
        del rows[0]['gates']['resource']
        result = self.score(rows)
        self.assertEqual(result['decision'], 'inconclusive')
        self.assertIn('missing_gate_evidence', result['reasons'])
    def test_invalid_durations_and_malformed_outcomes_are_inconclusive(self):
        for field in ('wall_s', 'timeout_s'):
            for value in (None, True, 0, -1, float('nan'), float('inf'), '8', 10**1000):
                with self.subTest(field=field, value=str(value)[:20]):
                    rows = self.rows()
                    rows[1][field] = value
                    result = self.score(rows)
                    self.assertEqual(result['decision'], 'inconclusive')
                    self.assertIn('invalid_duration', result['reasons'])
                    self.assertEqual(result['attempts'], 60)
                    self.assertEqual(result['fixtures'][rows[1]['fixture']]['candidate']['attempted'], 3)
                    self.assertIsNone(result['median_class_ratio'])
        for change, reason in (({'timeout_s': 119}, 'timeout_mismatch'),
                               ({'passed': 'yes'}, 'invalid_outcome'),
                               ({'status': 'success'}, 'invalid_outcome'),
                               ({'retries': 1}, 'retry_limit_exceeded')):
            with self.subTest(change=change):
                rows = self.rows()
                rows[1].update(change)
                result = self.score(rows)
                self.assertEqual(result['decision'], 'inconclusive')
                self.assertIn(reason, result['reasons'])
        rows = self.rows()
        rows[1]['wall_s'] = 121
        result = self.score(rows)
        self.assertEqual(result['decision'], 'reject')
        self.assertIn('fixture_success_regression', result['reasons'])
    def test_invalid_evidence_remains_charged_and_output_is_json_safe(self):
        import json
        rows = self.rows()
        rows[1]['wall_s'] = float('nan')
        result = self.score(rows)
        self.assertEqual(result['fixtures'][rows[1]['fixture']]['candidate']['charged_total_s'], 136)
        self.assertEqual(result['fixtures'][rows[1]['fixture']]['candidate']['charged_median_s'], 8)
        json.dumps(result, allow_nan=False)
        rows = self.rows()
        for row in rows:
            if row['arm'] == 'baseline':
                row['wall_s'] = 5e-324
        result = self.score(rows)
        self.assertEqual(result['decision'], 'inconclusive')
        self.assertIn('invalid_latency_ratio', result['reasons'])
        json.dumps(result, allow_nan=False)
    def test_malformed_attempts_are_not_counted_as_successes(self):
        import copy
        for change in ({'timeout_s': 119}, {'retries': 1}, {'retries': False}):
            with self.subTest(change=change):
                rows = self.rows()
                rows[1].update(change)
                before = copy.deepcopy(rows)
                result = self.score(iter(rows))
                self.assertEqual(rows, before)
                self.assertEqual(result['decision'], 'inconclusive')
                summary = result['fixtures'][rows[1]['fixture']]['candidate']
                self.assertEqual(summary['passed'], 2)
                self.assertEqual(summary['charged_total_s'], 136)


if __name__ == '__main__':
    unittest.main()
