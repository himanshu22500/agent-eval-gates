"""The reference agent: an order-support agent instrumented end to end.

It exists to exercise every part of agent-eval-gates against something
realistic: local tools, a retrieval step, an MCP tool server in another
process, an LLM loop, and a destructive tool (refunds) that must only run
under a policy. ``aeg scenario run`` uses it to show a prompt change causing
a regression, the gate blocking it, and the fix loop turning the failing
production trace into a regression test. All data is synthetic.
"""
