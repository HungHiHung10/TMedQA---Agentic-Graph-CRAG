import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile
import unicodedata
import unittest
from unittest.mock import patch
import zipfile
from collections import Counter, defaultdict
from bisect import bisect_right
from itertools import accumulate
from operator import index as int_index
from types import SimpleNamespace

from PIL import Image


class VieBookReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'notebooks/0.1-ocr-data-preparation.ipynb'
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        source = next(''.join(c['source']) for c in cells if 'def inspect_training_pairs(' in ''.join(c['source']))
        cls.ns = dict(globals(), PILImage=Image, MAX_MEMBER_BYTES=100_000, MAX_IMAGE_PIXELS=10_000)
        exec(compile(ast.parse(source), str(path), 'exec'), cls.ns)

        cls.ns['SCAN_SUFFIXES'] = {'.png', '.jpg'}
        cls.ns['MIB'] = 1024 ** 2
        cls.ns['GIB'] = 1024 ** 3
        pilot = next(''.join(c['source']) for c in cells if 'class VolumeReader(' in ''.join(c['source']))
        definitions = [node for node in ast.parse(pilot).body
                       if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), cls.ns)

    def test_range_budget_is_small_by_default_and_can_be_raised(self):
        budget = self.ns['scan_read_budget']
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(budget(), 1024 ** 3)
        with patch.dict(os.environ, {'VIEBOOKREAD_READ_GIB': '32'}):
            self.assertEqual(budget(), 32 * 1024 ** 3)
        for value in ('0', '65', 'unlimited'):
            with patch.dict(os.environ, {'VIEBOOKREAD_READ_GIB': value}):
                with self.assertRaisesRegex(ValueError, '1 to 64'):
                    budget()

    def test_volume_reader_seeks_and_caps_range_reads(self):
        volumes = (b'abcd', b'EFG', b'xyz')
        calls = []

        def fetch(volume, start, stop):
            calls.append((volume, start, stop))
            return volumes[volume][start:stop]

        with self.ns['VolumeReader']([4, 3, 3], fetch, budget=7, block_size=2) as stream:
            stream.seek(-2, os.SEEK_END)
            self.assertEqual(stream.read(), b'yz')
            stream.seek(3)
            self.assertEqual(stream.read(3), b'dEF')
            stream.seek(-2, os.SEEK_CUR)
            self.assertEqual(stream.readinto(bytearray(2)), 2)
            stream.seek(0)
            with self.assertRaises(self.ns['RangeBudgetExceeded']):
                stream.read(1)
        self.assertEqual(calls, [(2, 0, 2), (2, 2, 3), (0, 2, 4), (1, 0, 2)])

    def test_pilot_selects_only_matched_pages_from_three_books(self):
        names = [f'final/{book}/page_{page}.json' for book in range(4) for page in range(2)]
        members = [SimpleNamespace(filename=name.replace('final/', 'scans/').replace('.json', '.png'),
                                   uncompressed=50, is_file=True, is_symlink=False) for name in names]
        selected, counts = self.ns['pilot_selection'](members, names, 3, 1)
        self.assertEqual(list(selected), [f'scans/{book}/page_1.png' for book in range(3)])
        self.assertEqual(len(counts), 3)

    def test_even_sampling_keeps_short_books_and_spans_long_books(self):
        rows = [{'book_id': str(book), 'page_id': p}
                for book, length in enumerate([65, 100, 280]) for p in range(length, 0, -1)]
        selected = self.ns['select_training_pages'](rows, 3, 100)
        self.assertEqual(Counter(row['book_id'] for row in selected), {'0': 65, '1': 100, '2': 100})
        long_pages = [row['page_id'] for row in selected if row['book_id'] == '2']
        self.assertEqual((long_pages[0], long_pages[-1], len(set(long_pages))), (1, 280, 100))
        self.assertLessEqual(max(b - a for a, b in zip(long_pages, long_pages[1:])), 3)
        with self.assertRaisesRegex(ValueError, 'only 3'):
            self.ns['select_training_pages'](rows, 123, 100)

    def test_even_pilot_uses_numeric_page_order(self):
        names = [f'final/{book}/page_{page}.json' for book in range(3) for page in [1, 10, 2, 5]]
        members = [SimpleNamespace(filename=name.replace('final/', 'scans/').replace('.json', '.png'),
                                   uncompressed=50, is_file=True, is_symlink=False) for name in names]
        selected, _ = self.ns['pilot_selection'](members, names, 3, 2)
        self.assertEqual(set(selected), {f'scans/{book}/page_{page}.png'
                                        for book in range(3) for page in (1, 10)})

    def test_scan_volumes_order_and_missing_part(self):
        parts = [{'file': f'page_input.7z.{i:03}', 'bytes': 12} for i in (3, 1, 2)]
        ordered = self.ns['scan_parts'](parts + [{'file': 'final.zip', 'bytes': 10}])
        self.assertEqual([r['file'][-3:] for r in ordered], ['001', '002', '003'])
        with self.assertRaisesRegex(ValueError, 'non-contiguous'):
            self.ns['scan_parts'](parts[:2])

    def test_pilot_ignores_traversal_and_links(self):
        labels = [f'final/{i}/page_1.json' for i in range(3)]
        members = [SimpleNamespace(filename=f'scans/{i}/page_1.png', uncompressed=12,
                                   is_file=True, is_symlink=False) for i in range(2)]
        members += [SimpleNamespace(filename=name, uncompressed=12, is_file=True, is_symlink=link)
                    for name, link in [('scans/../2/page_1.png', False), ('scans/2/page_1.png', True)]]
        with self.assertRaisesRegex(ValueError, 'found 2'):
            self.ns['pilot_selection'](members, labels, 3, 1)

    def test_auto_pairs_split_and_conversation(self):
        with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(io.BytesIO(), 'w') as archive:
            root = Path(work)
            for book in range(4):
                folder = root / f'{book:03}'
                folder.mkdir()
                jpg = folder / 'page_01.png'
                Image.new('RGB', (20, 30), (book, 0, 0)).save(jpg)
                archive.writestr(f'final/{book:03}/page_1.json', json.dumps([
                    {'w': 20, 'h': 31 if book == 3 else 30}, {'text': ' a\u0301 '}, {'text': 'next line'},
                ]))
            pairs, indexed = self.ns['pair_pages'](archive.namelist(), root)
            rows, rejected = self.ns['inspect_training_pairs'](archive, pairs)
            self.assertEqual((indexed, len(rows), len(rejected)), (4, 3, 1))
            self.assertIn('dimensions differ', rejected[0]['reason'])
            report = self.ns['pair_diagnostics'](pairs, rows, rejected, ['004'])
            self.assertEqual((report['matched_books'], report['accepted_books']), (4, 3))
            missing, unmatched = report['books_without_valid_pairs']
            self.assertEqual(missing['book_id'], '003')
            self.assertEqual(missing['reasons'], {'Image/label dimensions differ': 1})
            self.assertEqual(unmatched, dict(book_id='004', matched=0, reasons={}, example=None))
            groups = self.ns['split_training_books'](rows, 42)
            self.assertEqual({s: len(r) for s, r in groups.items()}, dict(train=1, validation=1, test=1))
            self.assertEqual(len({r[0]['book_id'] for r in groups.values()}), 3)
            row = next(self.ns['training_rows'](groups['train'], '<image>\nFree OCR.'))
            user, assistant = row['messages']
            self.assertEqual(user['role'], '<|User|>')
            self.assertEqual(assistant['role'], '<|Assistant|>')
            self.assertEqual(assistant['content'], '\u00e1\nnext line')
            with Image.open(io.BytesIO(user['images'][0]['bytes'])) as image:
                self.assertEqual(image.size, (20, 30))
            with self.assertRaisesRegex(ValueError, 'changed'):
                record = groups['train'][0]
                Path(record['image_path']).write_bytes(b'changed')
                next(self.ns['training_rows']([record], '<image>'))

    def test_explicit_pairing_and_traversal(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = root / 'different-name.png'
            image.touch()
            mapping = root / 'pairs.csv'
            names = ['final/002/page_10.json']
            mapping.write_text(f'label_member,image_path\n{names[0]},{image.name}\n', encoding='utf-8')
            pairs, _ = self.ns['pair_pages'](names, root, mapping)
            self.assertEqual(pairs[0], (('002', 10), names[0], image.resolve()))
            mapping.write_text(f'label_member,image_path\n{names[0]},../escape.png\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'relative'):
                self.ns['pair_pages'](names, root, mapping)
