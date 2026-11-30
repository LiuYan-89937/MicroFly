"""Compare existing weighted-gradient diagnostics across supervised candidates."""
import json

import numpy as np


def summarize(path, *, through_epoch=None):
    records = [row['gradients'] for line in path.read_text().splitlines()
               if (row := json.loads(line)).get('event') == 'update' and 'gradients' in row
               and (through_epoch is None or row['epoch'] <= through_epoch)]
    if not records:
        return dict(diagnostic_updates=0)
    names = records[0]['term_norms']
    terms = {}
    for name in names:
        norms = np.array([r['term_norms'][name] for r in records])
        active = norms > 0
        changes = np.array([r['linearized_changes'][name] for r in records])
        terms[name] = dict(mean_gradient_norm=float(norms.mean()), active_updates=int(active.sum()),
            predicted_increase_fraction=float((changes[active] > 0).mean()) if active.any() else None,
            mean_linearized_change=float(changes.mean()))
    pairs = {}
    for pair in records[0]['pair_cosines']:
        values = np.array([r['pair_cosines'][pair] for r in records if r['pair_cosines'][pair] is not None])
        pairs[pair] = dict(active_updates=len(values), mean_cosine=float(values.mean()) if len(values) else None,
                          conflict_fraction=float((values < 0).mean()) if len(values) else None)
    # Recover grouped dot products from the recorded Gram matrix. No additional
    # forward/backward pass is needed to compare the combined imitation signal.
    grouped = []
    imitation = ('position', 'velocity', 'acceleration')
    risk_term = 'scoring' if 'scoring' in names else 'collision'
    for record in records:
        keys = list(record['term_norms'])
        norms = np.array([record['term_norms'][k] for k in keys])
        gram = np.diag(norms**2)
        for i, a in enumerate(keys):
            for j in range(i+1, len(keys)):
                cosine = record['pair_cosines'][f'{a}:{keys[j]}']
                gram[i, j] = gram[j, i] = (cosine*norms[i]*norms[j] if cosine is not None else 0.)
        selected = [keys.index(k) for k in imitation]
        collision = keys.index(risk_term)
        denominator = np.sqrt(max(0., gram[np.ix_(selected, selected)].sum()))*norms[collision]
        grouped.append(dict(cosine=gram[selected, collision].sum()/denominator if denominator else None,
            imitation_total_dot=float(gram[selected].sum()), collision_total_dot=float(gram[collision].sum()),
            imitation_step_change=sum(record['linearized_changes'][k] for k in imitation)))
    cosines = np.array([r['cosine'] for r in grouped if r['cosine'] is not None])
    alignment = dict(risk_term=risk_term,
        total_sacrifices_imitation_fraction=float(np.mean([r['imitation_total_dot'] < 0 for r in grouped])),
        actual_step_increases_imitation_fraction=float(np.mean([r['imitation_step_change'] > 0 for r in grouped])))
    alignment.update({f'imitation_{risk_term}_mean_cosine': float(cosines.mean()) if len(cosines) else None,
        f'imitation_{risk_term}_conflict_fraction': float((cosines < 0).mean()) if len(cosines) else None,
        f'total_sacrifices_{risk_term}_fraction': float(np.mean([r['collision_total_dot'] < 0 for r in grouped]))})
    isolation = [r['term_group_norms']['scoring']['navigation'] for r in records
                 if 'scoring' in r.get('term_group_norms', {}) and 'navigation' in r['term_group_norms']['scoring']]
    return dict(diagnostic_updates=len(records), terms=terms, pairs=pairs, grouped_alignment=alignment,
        mean_clipping_ratio=float(np.mean([r['clip_ratio'] for r in records if r['clip_ratio'] is not None])),
        scoring_navigation_gradient_max=max(isolation) if isolation else None,
        consistency_warning_updates=sum(any(r['consistency']['exceeds_tolerance'].values()) for r in records),
        diagnostic_seconds=sum(r['measurement_seconds'] for r in records))
