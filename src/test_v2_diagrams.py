"""Verify Ticket 12 high-resolution SVG + PNG diagram suite and manifest integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DIAGRAM_DIR = ROOT / 'outputs/v2_diagrams'
AUDIT_PATH = ROOT / 'outputs/v2_models/training_audit_v2.json'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


class TestV2Diagrams(unittest.TestCase):
    def test_manifest_and_all_10_files_valid(self):
        manifest_path = DIAGRAM_DIR / 'diagrams_manifest.json'
        self.assertTrue(manifest_path.exists(), f'Missing {manifest_path}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))

        self.assertFalse(manifest['test_opened'])
        self.assertFalse(audit['dataset']['test_opened'])
        self.assertTrue(audit['frozen_v1_unchanged'])
        self.assertEqual(manifest['diagram_count'], 5)
        self.assertEqual(len(manifest['diagrams']), 5)

        for entry in manifest['diagrams']:
            svg_p = DIAGRAM_DIR / entry['svg_file']
            png_p = DIAGRAM_DIR / entry['png_file']
            self.assertTrue(svg_p.exists(), f'Missing {svg_p}')
            self.assertTrue(png_p.exists(), f'Missing {png_p}')

            self.assertGreater(svg_p.stat().st_size, 10_000)
            self.assertGreater(png_p.stat().st_size, 10_000)
            self.assertEqual(svg_p.stat().st_size, entry['bytes_svg'])
            self.assertEqual(png_p.stat().st_size, entry['bytes_png'])
            self.assertEqual(_sha256(svg_p), entry['sha256_svg'])
            self.assertEqual(_sha256(png_p), entry['sha256_png'])

            svg_head = svg_p.read_text(encoding='utf-8', errors='replace')[:400]
            self.assertIn('<svg', svg_head)
            png_magic = png_p.read_bytes()[:8]
            self.assertEqual(png_magic, b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
