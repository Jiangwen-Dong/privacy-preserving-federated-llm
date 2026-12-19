import unittest

from fedllm.routing_repair import lexicon, omit, repair


class RepairTests(unittest.TestCase):
    def test_only_unambiguous_internal_edits_of_repeated_public_words(self):
        vocabulary = lexicon(["please card cash", "please card cash", "wallet"])
        self.assertEqual(repair("my crad?", vocabulary), "my card?")
        self.assertEqual(repair("plase, help", vocabulary), "please, help")
        self.assertEqual(repair("my wlal et", vocabulary), "my wlal et")
        for original in ("card", "CRAD", "walet", "crad plase", "crad@example.com", "http://crad.org",
                         "123crad", "crad42", "crad-123", "圓卡", "acrd"):
            self.assertEqual(repair(original, vocabulary), original)
        self.assertEqual(repair("crad", lexicon(["card card crad"])), "crad")
        self.assertEqual(repair("cat", lexicon(["cart cart coat coat"])), "cat")

    def test_deletion_drops_one_internal_letter_or_leaves_input_unchanged(self):
        self.assertEqual(omit("PIN 100"), "PIN 100")
        altered = omit("123 card!")
        self.assertIn(altered, ("123 crd!", "123 cad!"))
        self.assertEqual(altered, omit("123 card!"))
