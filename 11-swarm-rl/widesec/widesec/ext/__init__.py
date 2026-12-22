"""External benchmarks run through the Wide SEC swarm designs: BrowseComp-Plus, WideSearch, FinSearchComp.

Each adapter provides its corpus or search tool (a `core.Backend`), a task loader, the benchmark's own scorer, and its
note / rules / tips; `runner.run_ext_design` runs any design on it with `widesec.agents.run_agent`, and
`evaluate` writes results in the Wide SEC results format (results.jsonl + traj/).
"""
