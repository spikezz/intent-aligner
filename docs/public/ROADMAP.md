# Roadmap proposal: free local tool, paid team version

Status: **a proposal for the maintainer to accept, change or drop. Nothing here is decided.**

## The gap

Tools that record what coding agents do already exist. None of them says whether the agent did what the person asked.

- **AgentPlay** (Entelligence AI, Apache-2.0) replays Claude Code and Codex sessions locally for free. It shows the agent's actions; it does not model what the person wanted.
- **TraceRoot** (YC S25, Apache-2.0 apart from its `ee/` folders) traces agents in production and runs LLM detectors over each trace. Its verdict is per trace: did the task succeed or not.

Intent Aligner extracts the intents themselves, the person's and the agent's, links them to the observations that satisfied or blocked them, and points every edge back to the transcript. "The agent misunderstood the request at turn 12" is a question only an intent graph can answer.

## The model both neighbours use

Both companies give the single-user tool away and charge for the team layer:

| | Free entry | Paid layer (public pricing, December 2026) |
|---|---|---|
| Entelligence AI | AgentPlay, local, open source | Team code review and agent analytics, about $0.75 per credit |
| TraceRoot | Open-source platform, free cloud tier | Starter $30/month, Pro $200/month, Enterprise on request |

Developers adopt the free tool because it runs on their own machine and their sessions never leave it. Teams pay because nobody wants to host and join everyone's results themselves.

## Proposal for Intent Aligner

**1. Free and local (this repository).** Everything that works for one person on one machine stays open source:

- extraction, intent graphs and the replay page, as today;
- the Claude Code plugin: every session is cut into units automatically, and the intent graph is built at session end with the backend the user chooses;
- the same automation for Codex later.

Nothing leaves the machine unless the user picks a cloud model backend.

**2. Paid and hosted (a separate product, later).** It is built only on graphs that users choose to upload:

- a shared dashboard of where agents missed intent across a team: which requests get misread, by which agent and model, in which repositories;
- alerts when a session drifts from what was asked, for example a long run on the wrong goal or a "done" that the graph does not support;
- trends over time and per-agent comparisons, so a team can tell whether a model or prompt change helped;
- team administration: sign-in, retention, access control.

Pricing would sit near the neighbours' entry points (roughly tens of dollars per team per month to start), since teams already compare against them.

**3. Licence.** An Apache-2.0 core makes the free tool easy for companies and tool vendors to adopt, embed and integrate (AgentPlay's `agentplay/v1` format, TraceRoot detectors). The hosted product can stay closed or live in a separately licensed folder, as TraceRoot does with `ee/`. The licence change itself is a separate pull request.

## Open questions for the maintainer

1. Is a hosted team product something you want to build, or should the project stay a research tool?
2. Which data may a team upload: graphs only (intent text and edges), or transcript excerpts as evidence?
3. Codex first or team features first, after the Claude Code plugin?
