try:
    import spinnaker2
except ImportError:
    spinnaker2 = None
if spinnaker2 is not None:
    from spinnaker2 import hardware
    from spinnaker2 import snn, helpers

from collections import Counter

import numpy as np

from ..backend import Backend

# SpiNNaker 2 Hardware Backend
class HwSpinnaker(Backend):
    def __init__(self, net, debug=False, verbose=False):
        if spinnaker2 is None:
            raise ImportError("spinnaker2 package is required for HwSpinnaker")
        super().__init__(net, debug=debug, verbose=verbose)
        # Timing numbers for default models
        self.max_delay = 7
        self.max_relay_delay = 32

    # Set up SpiNNaker 2 simulation
    def to_backend(self, **kwargs):
        # Spike list input spikes (dictionary)
        self.input_spikes = {i: v for i, v in enumerate(self.input_data.values())}
        
        # Container for local neuron states (by group)
        self.neuron_states = dict()
        for name in self.group_count.keys():
            self.neuron_states[name] = dict()
            for state in self.model_registry[name]['state']:
                self.neuron_states[name][state] = []
        
        # Neuron states (by group)
        for n, data in enumerate(self.node_data):
            model_name = data['model']
            for state, state_dict in self.model_registry[model_name]['state'].items():
                if 'convert' in state_dict and state_dict['convert'] == 'complement':
                    self.neuron_states[model_name][state].append(1.0 - data[state])
                else:
                    self.neuron_states[model_name][state].append(data[state])

        # Container for local synapse states (by connection group)
        self.synapse_states = dict()
        for (n, s, t), variation in self.edge_groups.items():
            for v in variation.values():
                group_name = f"{n}_{s}_{t}" if v == 0 else f"{n}_{s}_{t}__{v}"
                self.synapse_states[group_name] = {'index_i': [], 'index_j': []}
                for state in self.model_registry[n]['state']:
                    self.synapse_states[group_name][state] = []

        # Containers for relays
        self.relay_states = dict()
        # Synapse states (by connection group)
        for s in range(self.num_nodes):
            for tk, data in self.edge_data[s].items():
                # For multigraphs, keys are (target_index, edge_key) tuples
                # For regular digraphs, these are just the target indices
                t = tk[0] if self.is_multigraph else tk
                group_name = data['group_name']
                # Divert data to relay data structures
                if (data['delay']-1) > self.max_delay:
                    if group_name not in self.relay_states:
                        self.relay_states[group_name] = {'index_i': [], 'index_j': []}
                        for state in self.model_registry[data['model']]['state']:
                            self.relay_states[group_name][state] = []
                    self.relay_states[group_name]['index_i'].append(self.local_index[s])
                    self.relay_states[group_name]['index_j'].append(self.local_index[t])
                    for state in self.model_registry[data['model']]['state']:
                        if state == 'delay':
                            # SpiNNaker has a default delay of 0 (to get to the next timestep)
                            self.relay_states[group_name]['delay'].append((data['delay']-1))
                        else:
                            self.relay_states[group_name][state].append(data[state])
                # Otherwise add data as normal
                else:
                    self.synapse_states[group_name]['index_i'].append(self.local_index[s])
                    self.synapse_states[group_name]['index_j'].append(self.local_index[t])
                    for state, state_dict in self.model_registry[data['model']]['state'].items():
                        if state == 'delay':
                            # SpiNNaker has a default delay of 0 (to get to the next timestep)
                            self.synapse_states[group_name]['delay'].append((data['delay']-1))
                        else:
                            self.synapse_states[group_name][state].append(data[state])

        # Network modifications to fit on hardware
        # Handle delays longer than max_delay for a neuron
        # TODO: turn this into an actual delay pipeline
        self.relay_count = 0
        self.relay_delay = []
        self.relay_pipeline = dict()
        for (name, source, target), variation in self.edge_groups.items():
            for v in variation.values():
                group_name = f"{name}_{source}_{target}" if v == 0 else f"{name}_{source}_{target}__{v}"
                if group_name in self.relay_states:
                    for r in range(len(self.relay_states[group_name]['index_i'])):
                        # Convert connections to relays
                        delay = self.relay_states[group_name]['delay'][r]
                        delay_div = int(int(delay) // self.max_relay_delay)
                        delay_rem = int(int(delay) % self.max_relay_delay)
                        # Source to relay
                        relay_name = f"SR_{group_name}"
                        self.relay_pipeline[relay_name] = {'index_i': [], 'index_j': []}
                        for state in self.model_registry[name]['state']:
                            self.relay_pipeline[relay_name][state] = []
                        self.relay_pipeline[relay_name]['source'] = source
                        self.relay_pipeline[relay_name]['target'] = 'RELAY'
                        self.relay_pipeline[relay_name]['index_i'].append(
                            self.relay_states[group_name]['index_i'][r])
                        self.relay_pipeline[relay_name]['index_j'].append(
                            self.relay_count)
                        for state in self.model_registry[name]['state']:
                            self.relay_pipeline[relay_name][state].append(0)
                        # Relay to relay (optional)
                        for d in range(delay_div):
                            relay_name = f"RR_{group_name}"
                            if relay_name not in self.relay_pipeline:
                                self.relay_pipeline[relay_name] = {'index_i': [], 'index_j': []}
                                for state in self.model_registry[name]['state']:
                                    self.relay_pipeline[relay_name][state] = []
                                self.relay_pipeline[relay_name]['source'] = 'RELAY'
                                self.relay_pipeline[relay_name]['target'] = 'RELAY'
                            self.relay_pipeline[relay_name]['index_i'].append(
                                self.relay_count)
                            self.node_map[f"backend_relay[{self.relay_count}]"] = self.num_nodes + self.relay_count
                            self.relay_count += 1
                            self.relay_delay.append(self.max_relay_delay)
                            self.relay_pipeline[relay_name]['index_j'].append(
                                self.relay_count)
                            for state in self.model_registry[name]['state']:
                                self.relay_pipeline[relay_name][state].append(0)
                        # Relay to target
                        relay_name = f"RT_{group_name}"
                        self.relay_pipeline[relay_name] = {'index_i': [], 'index_j': []}
                        for state in self.model_registry[name]['state']:
                            self.relay_pipeline[relay_name][state] = []
                        self.relay_pipeline[relay_name]['source'] = 'RELAY'
                        self.relay_pipeline[relay_name]['target'] = target
                        self.relay_pipeline[relay_name]['index_i'].append(
                            self.relay_count)
                        self.node_map[f"backend_relay[{self.relay_count}]"] = self.num_nodes + self.relay_count
                        self.relay_count += 1
                        self.relay_delay.append(delay_rem)
                        self.relay_pipeline[relay_name]['index_j'].append(
                            self.relay_states[group_name]['index_j'][r])
                        for state in self.model_registry[name]['state']:
                            if state == 'delay':
                                # Should be possible to use up to self.max_delay here
                                self.relay_pipeline[relay_name][state].append(0)
                            else:
                                # States only relevant for last connection
                                self.relay_pipeline[relay_name][state].append(
                                    self.relay_states[group_name][state][r])
        
        # SpiNNaker Network
        self.spin_net = snn.Network("spin_net")
        self.input_groups = dict()
        self.neuron_groups = dict()
        self.synapse_groups = dict()
        self.relay_groups = dict()

        # Input and neuron Populations
        for name, count in self.group_count.items():
            # Spike input group
            if self.model_registry[name]['graph_type'] == 'input':
                self.input_groups[name] = snn.Population(
                    size=count, neuron_model=self.model_registry[name]['model_type'],
                    params=self.input_spikes, name=name)

            # Regular neuron model group
            elif self.model_registry[name]['graph_type'] == 'neuron':
                # Copy over states to params
                params = dict()
                for state in self.model_registry[name]['state']:
                    params[state] = self.neuron_states[name][state]
                for key, value in self.group_params[name].items():
                    params[key] = value
                self.neuron_groups[name] = snn.Population(
                    size=count, neuron_model=self.model_registry[name]['model_type'],
                    params=params, name=name, record=["spikes"])

        # Synapse Projections
        for (name, source, target), variation in self.edge_groups.items():
            for v in variation.values():
                group_name = f"{name}_{source}_{target}" if v == 0 else f"{name}_{source}_{target}__{v}"
                # Copy over connections
                conns = [list(conn) for conn in zip(
                    self.synapse_states[group_name]['index_i'],
                    self.synapse_states[group_name]['index_j'],
                    self.synapse_states[group_name]['weight'],
                    self.synapse_states[group_name]['delay'])]
                if self.model_registry[source]['graph_type'] == 'input':
                    self.synapse_groups[group_name] = snn.Projection(
                        pre=self.input_groups[source], post=self.neuron_groups[target],
                        connections=conns)
                else:
                    self.synapse_groups[group_name] = snn.Projection(
                        pre=self.neuron_groups[source],post=self.neuron_groups[target],
                        connections=conns)

        # Relay Populations and Projections
        if self.relay_count:
            self.group_count['RELAY'] = self.relay_count
            self.neuron_groups['RELAY'] = snn.Population(
                size=self.relay_count, neuron_model='relay',
                params={'delay': self.relay_delay}, name='RELAY', record=["spikes"])
            for relay_name in self.relay_pipeline:
                source = self.relay_pipeline[relay_name]['source']
                target = self.relay_pipeline[relay_name]['target']
                # Copy over connections
                conns = [list(conn) for conn in zip(
                    self.relay_pipeline[relay_name]['index_i'],
                    self.relay_pipeline[relay_name]['index_j'],
                    self.relay_pipeline[relay_name]['weight'],
                    self.relay_pipeline[relay_name]['delay'])]
                if source == 'RELAY' or self.model_registry[source]['graph_type'] != 'input':
                    self.relay_groups[relay_name] = snn.Projection(
                        pre=self.neuron_groups[source], post=self.neuron_groups[target],
                        connections=conns)
                else:
                    self.relay_groups[relay_name] = snn.Projection(
                        pre=self.input_groups[source], post=self.neuron_groups[target],
                        connections=conns)

        # Add all the objects to the network
        for value in self.input_groups.values():
            self.spin_net.add(value)
        for value in self.neuron_groups.values():
            self.spin_net.add(value)
        for value in self.synapse_groups.values():
            self.spin_net.add(value)
        for value in self.relay_groups.values():
            self.spin_net.add(value)

    # Run hardware backend
    def run_backend(self, timesteps=1, **kwargs):
        self.timesteps = timesteps
        # Let the hardware choose for now (but should allow for kwargs)
        self.board = hardware.SpiNNcloud48NodeBoard()
        self.board.run(self.spin_net, self.timesteps)
    
    # Read spikes from spike monitors (in group order)
    def read_spikes(self):
        self.spike_list = []
        # There are no spike monitors for the input neurons
        # Get them directly from the params
        for value in self.input_groups.values():
            spike_times = value.params
            self.spike_list.extend([times for times in spike_times.values()])
        # Neuron groups with spike monitors
        for value in self.neuron_groups.values():
            spike_times = value.get_spikes()
            self.spike_list.extend([times for times in spike_times.values()])

        return self.spike_list
