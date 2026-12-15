"""Regression tests for standalone notebook functions, without model downloads."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]


def functions(name):
    notebook = json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf-8'))
    namespace = dict(np=np, sparse=sparse, Path=Path,
                     json=json, hashlib=hashlib)
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or source.lstrip().startswith('%'):
            continue
        tree = ast.parse(source)
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), name, 'exec'), namespace)
    return namespace


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunk = functions('1-chunking.ipynb')
        cls.embed = functions('2-embedding.ipynb')

    def test_semantic_boundaries(self):
        group = self.chunk['group_units']
        self.assertEqual(group([], [], .35), [])
        self.assertEqual(group(['a'], [], .35), ['a'])
        self.assertEqual(group(['a', 'b', 'c'], [.1, .35], .35), ['a\n\nb', 'c'])
        with self.assertRaises(ValueError):
            group(['a', 'b'], [], .35)

    def test_bm25_formula(self):
        counts = np.array([[2, 1, 0], [0, 1, 1], [0, 0, 0]])
        actual, idf, average = self.embed['build_bm25'](sparse.csr_matrix(counts))
        expected = np.zeros_like(counts, dtype=float)
        for row in range(3):
            for col in range(3):
                tf = counts[row, col]
                df = np.count_nonzero(counts[:, col])
                expected[row, col] = np.log(1 + (3-df+.5)/(df+.5)) * tf * 2.2 / (
                    tf + 1.2 * (.25 + .75 * counts[row].sum()/average))
        np.testing.assert_allclose(actual.toarray(), expected, rtol=1e-6)
        self.assertTrue(np.isfinite(idf).all())
        with self.assertRaises(ValueError):
            self.embed['build_bm25'](sparse.csr_matrix(counts), b=2)
        with self.assertRaises(ValueError):
            self.embed['build_bm25'](sparse.csr_matrix((2, 3)))

    def test_empty_lexical_results(self):
        self.assertEqual(self.embed['top_rows'](np.zeros(3), 5, True), [])

    def test_rrf(self):
        ranks, scores = self.embed['fuse_ranks']([[0, 1], [1, 2]])
        self.assertEqual(ranks[0], 1)
        self.assertAlmostEqual(scores[1], 1/62 + 1/61)
        self.assertEqual(self.embed['fuse_ranks']([[], []]), ([], {}))
        self.assertAlmostEqual(self.embed['fuse_ranks']([[0, 0]])[1][0], 1/61)

    def test_chunk_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / 'chunks.jsonl'
            record = dict(chunk_id='one', strategy='structure', embedding_text='content')
            path.write_text(json.dumps(record)+'\n', encoding='utf-8')
            manifest = dict(schema_version=1, status='complete', strategies=['structure'],
                            selected_strategy='structure', chunk_count=1,
                            artifact_sha256={'chunks.jsonl': hashlib.sha256(path.read_bytes()).hexdigest()})
            (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            self.assertEqual(self.embed['read_chunks'](folder)[1], [record])
            with self.assertRaises(ValueError):
                self.embed['read_chunks'](folder, 'semantic')
            path.write_text('modified', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                self.embed['read_chunks'](folder)


if __name__ == '__main__':
    unittest.main()
