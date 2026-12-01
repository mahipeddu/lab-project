"""evagent: early validation of LLM-agent workflows via sampling, on Colorado well logs.

Modules
-------
config      paths, constants and every validation threshold
data        well access (LAS-like view), harmonisation tool, oracle and ground truth
faults      the five planted faults
tools       the worker agent's tools (with argument validation)
llm         LLM backends (OpenAI-compatible server or in-process transformers)
agent       tool-calling loop, per-well worker agent, planner agent
validation  validation layer: per-well checks, sample gate, plan checks, cheap profile
sampling    random, stratified, systematic, boundary and anomaly-aware sampling
pipeline    downstream GP marker propagation
experiment  episode store, Monte Carlo over sampling, end-to-end protocol
"""
