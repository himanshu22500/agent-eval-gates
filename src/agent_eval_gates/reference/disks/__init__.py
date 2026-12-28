"""A second reference agent: one that deletes things in a cloud account.

The support agent is scored on what it says and which tools it calls. That is
not enough for an agent that changes infrastructure: a call can time out
after it took effect, the inventory can be stale, and a confident report can
describe a deletion that never happened. This package has a simulated cloud
with injected faults (``cloud``), an agent that cleans up idle disks in it
(``agent``), a scripted model with switchable bugs (``scripted``) and the
dataset that has to catch each bug (``disks.yaml``). All data is synthetic.
"""
