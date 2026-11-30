"""Place the frozen visual circuit and trainable navigation parameters."""


def new_model(config, trajectory, dynamics, device):
    from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
    return configure_training_model(SequencePrimitiveModel(config, trajectory, dynamics), device)


def configure_training_model(model, device):
    model.fit_condition_statistics({})  # The explicit 'none' mode sets identity coordinates.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith('flyvis.') or name.startswith('flyvis.readout.encoder.'))
    model.to(device)
    # Readiness is control metadata, not a GPU operand. Reading a device scalar
    # in every fusion call otherwise forces the queued visual work to finish.
    model.condition_statistics_ready = model.condition_statistics_ready.cpu()
    model.flyvis.to('cpu')
    model.flyvis.readout.encoder.to(device)
    return model
