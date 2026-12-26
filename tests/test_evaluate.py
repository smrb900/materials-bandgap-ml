import unittest
from evaluate import group, split, metrics, predict
class TestEvaluation(unittest.TestCase):
    def test_reduced_formula(self):
        self.assertEqual(group(['Mo','S','S']), group(['S','Mo','S','Mo','S','S']))
    def test_group_holdout(self):
        a=group(['Mo','S']); b=group(['W','S']); c=group(['Ti','O'])
        rows=[(g,{},(),1) for g in (a,a,b,b,c,c)]
        train,test=split(rows)
        self.assertFalse({r[0] for r in train} & {r[0] for r in test})
    def test_regression(self):
        self.assertEqual(predict([(0,),(5,)], [1,9], (1,), k=1), 1)
        self.assertEqual(metrics([1,2], [1,2]), (0,0))
