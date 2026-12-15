# Model registry
model_registry = {'pLIF': {'graph_type': 'neuron',
                           'model_type': 'lif_prob_32bit',
                           'state': {'v_init':      {'mapfrom': 'voltage',   'default': 0.0},
                                     'threshold':   {'mapfrom': 'threshold', 'default': 10.0},
                                     'v_reset':     {'mapfrom': 'reset',     'default': 0.0},
                                     'i_offset':    {'mapfrom': 'bias',      'default': 0.0},
                                     'alpha_decay': {'mapfrom': 'leak',      'default': 0.0,
                                                     'convert': 'complement'},
                                     'firing_prob': {'mapfrom': 'prob',      'default': 1.0}},
                           'param': {'reset':       {'mapfrom': None,
                                                     'default': 'reset_to_v_reset'}}},
                 }