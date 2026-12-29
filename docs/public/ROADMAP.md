# Roadmap proposal: a free local tool, and an open question about teams

Status: **a proposal for the maintainer to accept, change or drop. Nothing here is decided.**

## The gap

Tools that record what coding agents do already exist. As far as we can tell, none of them models what the person asked for and checks the agent's work against it.

- **AgentPlay** (Entelligence AI) replays Claude Code and Codex sessions locally. It shows the agent's actions; it does not model what the person wanted.
- **TraceRoot** (YC S25) traces agents in production and runs LLM detectors over each trace. Its verdict is per trace: did the task succeed or not.

Intent Aligner extracts the intents themselves, the person's and the agent's, links them to the observations that satisfied or blocked them, and points every edge back to the transcript. "The agent misunderstood the request at turn 12" is a question this graph is built to answer.

## Scope of the free local tool (this repository)

The proposal is that everything that works for one person on one machine stays in this repository, as you decide:

- extraction, intent graphs and the replay page, as today;
- **planned:** a Claude Code plugin that cuts every session into units automatically and builds the intent graph at session end with the backend the user chooses (the pull request for it, #4, is not merged yet);
- **planned:** the same automation for Codex later.

The tool runs on the user's machine; the model backend is the user's choice.

## An open idea: a hosted team version

A team layer on top of the local tool is an idea, not a plan. If it ever exists, it would be built only on graphs that users choose to upload, and could include:

- a shared view of where agents missed intent across a team: which requests get misread, by which agent and model;
- alerts when a session drifts from what was asked;
- trends over time and per-agent comparisons.

Whether to build any of this is yet to be decided.

## Open questions for the maintainer

1. Is a hosted team product something you want to build, or should the project stay a research tool?
2. Which data may a team upload: graphs only (intent text and edges), or transcript excerpts as evidence?
3. Codex first or team features first, after the Claude Code plugin?
