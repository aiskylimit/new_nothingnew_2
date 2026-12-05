import unittest

from eval.evaluate_math import extract_boxed_answer, grade_answer


class EvalAnswersTest(unittest.TestCase):
    ground_truth = r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}"
    positive = r"\frac{-1 + \sqrt{17}}{2}"
    negative = r"\frac{-1 - \sqrt{17}}{2}"

    def test_adjacent_final_boxes_are_graded_as_a_set(self):
        for first, second in ((self.positive, self.negative), (self.negative, self.positive)):
            response = rf"<think>\boxed{{42}}</think> Final answer: $$\boxed{{{first}}}, \quad \boxed{{{second}}}$$"
            self.assertTrue(grade_answer(extract_boxed_answer(response, self.ground_truth), self.ground_truth))

    def test_incomplete_or_overcomplete_answers_do_not_pass(self):
        for response in (
            rf"\boxed{{{self.positive}}} is one intermediate result. Final answer: \boxed{{{self.negative}}}",
            rf"\boxed{{{self.positive}}}, \boxed{{{self.negative}}}, \boxed{{42}}",
            rf"\boxed{{{self.positive}}}, \boxed{{{self.positive}}}",
        ):
            self.assertFalse(grade_answer(extract_boxed_answer(response, self.ground_truth), self.ground_truth))

    def test_single_box_list_and_scalar_answer(self):
        response = rf"\boxed{{{self.positive}, {self.negative}}}"
        self.assertTrue(grade_answer(extract_boxed_answer(response, self.ground_truth), self.ground_truth))
        self.assertEqual(extract_boxed_answer(r"\boxed{4}, \boxed{2}", "2"), "2")
