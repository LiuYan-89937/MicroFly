"""A directory move must preserve existing visual caches and reject unrelated graphs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from microfly.resources import model_contract_matches, recorded_asset_path
from microfly_fixed_axis import load_profile


class ModelLayoutTest(unittest.TestCase):
    def test_only_registered_relocations_preserve_a_contract(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            current = root / 'assets/graph.pt'
            current.parent.mkdir()
            current.touch()
            old = root / 'previous/graph.pt'
            (current.parent / 'relocations.json').write_text(
                json.dumps({'previous/graph.pt': 'assets/graph.pt'}))
            requested = {'graph': str(current), 'width': 160}
            recorded = dict(requested, graph=str(old))
            self.assertEqual(recorded_asset_path(old), current)
            self.assertTrue(model_contract_matches(recorded, requested))
            self.assertFalse(model_contract_matches(dict(recorded, width=80), requested))
            self.assertFalse(model_contract_matches(dict(recorded, graph=str(root/'other/graph.pt')), requested))

    def test_profile_resolves_current_camera_without_other_models(self):
        path = Path(__file__).resolve().parents[2] / 'configs/models/fixed-axis-dual-trajectory.toml'
        profile = load_profile(path)
        self.assertTrue(profile['camera'].is_file())
        self.assertEqual(profile['candidates'], 2)
        self.assertNotIn('base_profile', profile)
