"""Fixed-axis visual policy and simulated-time feedback test."""
from microfly.resources import model_contract_matches
import time

import numpy as np
import torch

from tools.simulation.frozen_circuit import FrozenCircuit
from microfly_fixed_axis import FixedWorldAxis
from tools.local_scenario_expert.prefix_rendering import encode_depth, read_depth
from tools.local_scenario_expert.workflow import paired_components
from tools.simulation.policy_inputs import candidate_scores, exposure_execution_inputs
from tools.simulation.guidance import reference_for_curve
from tools.teacher_training.config import configure_training_model


def row(value):
    return torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)


def measured_depth(decoder, disturbance, encoding, message, stamp):
    depth, _ = decoder.decode(message)
    noisy = disturbance.apply(depth.numpy()[0], stamp)[0]
    return read_depth(encode_depth(noisy, encoding), encoding)


def forecast_reference(prediction, state, began, *, reverse_risk=False, map_contact=None,
                       early_review=None, handoff_s=None, speed_mps=None, samples=None):
    diagnostic = {}
    preferred, _ = prediction.preferred_indices()
    index = int(preferred.item())
    if reverse_risk:
        if prediction.horizon_s.shape != (2,):
            raise ValueError('The inverse-risk ablation requires two candidates.')
        index = 1 - index
    elif map_contact is not None:
        query_start = time.perf_counter()
        index, diagnostic = map_contact.choose(prediction, state, index)
        diagnostic['map_query_ms'] = (time.perf_counter() - query_start) * 1000
    if early_review is not None:
        references = [reference_for_curve(prediction.select(i), state)
                      for i in range(len(prediction.preference_logits))]
        index, observed = early_review.select(references, prediction.preference_logits.numpy(), handoff_s,
                                              speed_mps, samples)
        reference = references[index]
        diagnostic.update(observed)
    else:
        reference = reference_for_curve(prediction.select(index), state)
    if hasattr(prediction, 'segment_clearance_m'):
        diagnostic['segment_clearance_m'] = prediction.segment_clearance_m.tolist()
    paths = getattr(prediction, 'execution_curves', prediction).sample_uniform(31).position.numpy() @ state.world_from_body.T + state.position_world
    return reference, dict(selected=index, **candidate_scores(prediction),
                           paths=paths.tolist(), network_ms=(time.perf_counter() - began) * 1000, **diagnostic)


class Policy:
    def __init__(self, cfg, disturbance, decoder, data, checkpoint, origin, direction, speed, *, reverse_risk=False, map_contact=None, height_world_m=None):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        identity = saved['identity']
        expected = identity['cache']['contract']
        if expected['configuration'] != data or not model_contract_matches(expected['model'], cfg.identity()):
            raise ValueError('Checkpoint and visual contracts disagree')
        self.trajectory = identity['trajectory']
        self.checkpoint_epoch = int(saved['progress']['epoch'])
        options=identity['settings']['model']; cls,*_=paired_components(data,options['scoring'])
        self.model=configure_training_model(cls(cfg,identity['trajectory'],identity['dynamics'],options['candidate_count'],scoring=options['scoring']),'cpu')
        self.model.load_state_dict(saved['model'],strict=True);self.model.eval().requires_grad_(False)
        self.selection_policy = self.model.selection_policy
        self.model.flyvis.circuit=FrozenCircuit(self.model.flyvis.circuit)
        self.dt=cfg.sample_period_s;self.speed=speed;self.encoding=data['rendering']['depth_encoding'];self.decoder=decoder;self.disturbance=disturbance
        self.axis=FixedWorldAxis(origin,direction);self.horizon=identity['trajectory']['fixed_duration_s'];self.gravity=identity['dynamics']['gravity_mps2']
        self.height_world_m = height_world_m
        self.reverse_risk = reverse_risk
        self.state=None;self.last_stamp=None
        self.map_contact = map_contact
        # Compile the already-validated CPU kernel before starting the physical clock.
        with torch.inference_mode():
            self.model.flyvis.observe_sequence(torch.zeros(1,1,1,cfg.height,cfg.width),None,torch.tensor([[self.dt]]),capture=False)

    @torch.inference_mode()
    def observe(self,message,stamp,capture):
        measured=measured_depth(self.decoder,self.disturbance,self.encoding,message,stamp)
        dt=self.dt if self.last_stamp is None else stamp-self.last_stamp
        self.last_stamp=stamp
        act,cov,self.state=self.model.flyvis.observe_sequence(torch.from_numpy(measured)[None,None,None],self.state,torch.tensor([[dt]],dtype=torch.float32),capture=capture)
        visual=self.model.flyvis.readout.capture_features(act,cov) if capture else None
        return visual,float(np.mean(measured>0)),measured

    @torch.inference_mode()
    def infer(self,visual,state,*,depth_frame=None,cross_track_m=None,handoff_s=None,early_review=None):
        began=time.perf_counter();rot=state.world_from_body;r=row(rot)
        cond=self.axis.at(row(state.position_world),r)
        if cross_track_m is not None:
            cond['cross_track_m'] = torch.full_like(cond['cross_track_m'], cross_track_m)
        offset = None if self.height_world_m is None else self.height_world_m - state.position_world[2]
        cond.update(exposure_execution_inputs(self.model, depth_frame, offset))
        pred=self.model.forward_cached(*visual,velocity_body_mps=row(rot.T@state.velocity_world),acceleration_body_mps2=row(rot.T@state.acceleration_world),desired_speed_mps=row([self.speed]),world_from_body=r,**cond).select(0)
        return forecast_reference(pred,state,began,reverse_risk=self.reverse_risk,
                                  map_contact=self.map_contact,early_review=early_review,
                                  handoff_s=handoff_s,speed_mps=self.speed,samples=self.model.samples)


def execute(*args,**kwargs):
    from tools.simulation.closed_loop import fly
    return fly(*args,**kwargs)
