import unittest
from local_provider import verification

class VerificationCLITests(unittest.TestCase):
    def test_explicit_context_preserves_output_reserve(self):
        parser=verification.make_parser()
        args=parser.parse_args(['--memory-log','fixture.jsonl','--context','190464','--output-reserve','8192'])
        self.assertEqual(verification.input_budget(args.context,args.output_reserve),182272)
    def test_invalid_reserve_refuses_instead_of_truncating(self):
        with self.assertRaises(ValueError):verification.input_budget(8192,8192)

if __name__=='__main__':unittest.main()
