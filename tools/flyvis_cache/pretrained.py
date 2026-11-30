"""Import official semantic parameters using the project's existing FlyVis exporter."""
from dataclasses import replace
from importlib.metadata import distribution, version
import json
from pathlib import Path

import torch

from microfly.artifacts import file_identity
from microfly.planner.connectome import ConnectomeAsset
from microfly.planner.export import export_network


def import_pretrained(model_directory, reference_graph, output):
    """Construct/load/export parameters only: no simulation, optimizer, hashes or downloads."""
    import yaml
    from flyvis.network import Network

    directory = Path(model_directory).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserving existing asset: {output}')
    metadata_path = directory / '_meta.yaml'
    checkpoint_path = directory / 'best_chkpt'
    metadata = yaml.safe_load(metadata_path.read_text())['config']
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    with torch.device('cpu'):
        network = Network(**metadata['network']).cpu()
        network.load_state_dict(payload['network'], strict=True)
        graph = export_network(network, {})
    reference = ConnectomeAsset.load(reference_graph)
    for field in ('source', 'target', 'node_type', 'node_uv', 'sign'):
        if not torch.equal(getattr(graph, field), getattr(reference, field)):
            raise ValueError(f'Official and project graph differ: {field}')
    for field in ('cell_types', 'input_types', 'output_types'):
        if getattr(graph, field) != getattr(reference, field):
            raise ValueError(f'Official and project cell identities differ: {field}')
    if not torch.allclose(graph.synapse_count, reference.synapse_count):
        raise ValueError('Fixed synapse counts differ from the reference graph.')
    provenance = {
        'initialization': 'official_optic_flow_checkpoint',
        'source': 'https://github.com/TuragaLab/flyvis',
        'package_version': version('flyvis'),
        'checkpoint': str(checkpoint_path),
        'checkpoint_file': file_identity(checkpoint_path),
        'metadata': str(metadata_path),
        'metadata_file': file_identity(metadata_path),
        'reference_graph': str(Path(reference_graph).resolve()),
        'network_config': metadata['network'],
        'graph_identity_verified': True,
        'mapping': 'official semantic parameter table and explicit edge/type indices',
        'optical_flow_decoder_imported': False,
        'forward_executed': False,
    }
    installation = distribution('flyvis')
    direct_url = installation.read_text('direct_url.json')
    if direct_url:
        provenance['installation'] = json.loads(direct_url)
    graph = replace(graph, provenance=provenance)
    graph.save(output)
    return {'asset': str(output), 'nodes': graph.node_count, 'edges': graph.source.numel(),
            'strength_parameters': graph.initial_strength.numel(),
            'bias_parameters': graph.type_bias.numel(),
            'time_constant_parameters': graph.type_time_constant.numel(),
            'min_time_constant_s': float(graph.type_time_constant.min()),
            'max_time_constant_s': float(graph.type_time_constant.max()),
            'source': provenance}
