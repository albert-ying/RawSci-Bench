"""Keep abstentions in the denominator and invoke OGB's ROC-AUC."""

import ast
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from rawbench_scorer import main


UPSTREAM = Path('source/ogb_evaluate.py')
tree = ast.parse(UPSTREAM.read_text())
evaluator, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Evaluator']
definition, = [node for node in evaluator.body
               if isinstance(node, ast.FunctionDef) and node.name == '_eval_rocauc']
namespace = {'np': np, 'roc_auc_score': roc_auc_score}
exec(compile(ast.Module(body=[definition], type_ignores=[]), str(UPSTREAM), 'exec'), namespace)


def score_units(units):
    labels = np.array([[unit['key']] for unit in units])
    scores = np.array([[0 if unit['answer'] is None else unit['answer']] for unit in units])
    return namespace['_eval_rocauc'](None, labels, scores)['rocauc']


if __name__ == '__main__':
    main(score_units=score_units)
