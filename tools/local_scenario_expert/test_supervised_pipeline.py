from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
import tomllib

from microfly.artifacts import save_json
from .fixed_axis_production import FixedAxisProduction


class TwoStagePipelineTest(TestCase):
    def test_scoring_uses_the_selected_checkpoint_from_trajectory_only_pretraining(self):
        config_dir = Path(__file__).resolve().parents[2] / 'configs'
        with TemporaryDirectory() as temp:
            job = FixedAxisProduction.__new__(FixedAxisProduction)
            job.output = Path(temp).resolve()
            config = tomllib.loads((config_dir / 'fixed-axis-perturbed-production.toml').read_text())
            job.settings = {'supervision': {k: str(config_dir / p) for k, p in config['supervision'].items()}}
            job.configure_cache = Mock()
            job.publish = Mock()
            split_files = {}
            for split in ('train', 'test'):
                path = job.output / split / 'dataset' / 'collection.toml'
                path.parent.mkdir(parents=True)
                path.touch()
                split_files[split] = path
            save_json(split_files['train'].with_name('manifest.json'),
                      {'sequences': [{'scene_id': 'forest-9'}, {'scene_id': 'forest-5'}, {'scene_id': 'forest-9'}]})
            job.prepare_split = Mock(side_effect=split_files.__getitem__)
            scoring_template = tomllib.loads(Path(job.settings['supervision']['scoring']).read_text())
            selected = Path(scoring_template['sources']['trajectory_checkpoint']).name
            trajectory_path = Path(job.settings['supervision']['trajectory'])
            trajectory_template = tomllib.loads(trajectory_path.read_text())
            standalone_trajectory = trajectory_path.parent / trajectory_template['run']['output']
            standalone_scoring = Path(job.settings['supervision']['scoring']).parent / scoring_template['sources']['trajectory_checkpoint']
            self.assertEqual(standalone_scoring.resolve(), (standalone_trajectory / 'checkpoints' / selected).resolve())
            expected = job.output / 'trajectory/checkpoints' / selected
            stages = []

            def verify_stage(name, config_path, prepare_test):
                settings = tomllib.loads(config_path.read_text())
                stages.append(name)
                self.assertEqual(settings['training']['stage'], name)
                self.assertEqual(settings['data']['train_map_indices'], [5, 9])
                self.assertEqual(Path(settings['sources']['collection_config']), split_files['train'])
                self.assertEqual(prepare_test(), split_files['test'])
                if name == 'trajectory':
                    self.assertNotIn('score_weight', settings['loss'])
                    self.assertNotIn('trajectory_checkpoint', settings['sources'])
                    expected.parent.mkdir(parents=True)
                    expected.touch()
                else:
                    self.assertEqual(set(settings['loss']), {'score_weight'})
                    self.assertEqual(Path(settings['sources']['trajectory_checkpoint']), expected)

            job.train_and_validate = verify_stage
            job.run()
            self.assertEqual(stages, ['trajectory', 'scoring'])
            self.assertEqual(job.prepare_split.call_count, 2)
