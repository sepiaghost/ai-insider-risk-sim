# AI Agent Insider Risk Simulation

A what-if Monte Carlo simulation of a fictional hospital that runs 12 clinical AI agents, built for Section 6 of the paper **"The AI Insider: Rethinking Insider Threat for Autonomous Agents"** ([read it on alphaXiv](https://www.alphaxiv.org/abs/2612.ai-insider-autonomous-agent-threats) or [on the blog](https://sepiaghost.github.io/ai-insider-threat.html)). It compares how much simulated yearly loss each control removes: prompt rules, least privilege, approval gates, lifecycle and goal hygiene, and agent monitoring.

**Try it in the browser:** open `index.html` (or the GitHub Pages link for this repo). Move the sliders and the chart updates.

![Mean annual simulated loss by control scenario](results/comparison.png)

## What this is, and is not

Every hospital number is invented. Nobody knows the real-world rate of AI agent misconduct, and Anthropic's agentic misalignment study found no evidence of it in real deployments. Read the ranking of the controls and how it changes with the assumptions, not the dollar totals. The "architecture beats prompt rules" result is partly built in, because prompt rules act only on the motive pathway while access limits and gates act on both pathways.

## Model

- **Motive pathway:** lifecycle events an agent can see (replacement, deprecation, permission cuts) plus strongly worded goals raise the chance of a harmful action.
- **Hijack pathway:** prompt injection through inbound documents hijacks an agent.
- An approval gate can block a harmful action. One that gets through exposes a share of the records the agent can reach, stays undetected for a random time, and costs $250,000 plus $165 per record, adjusted by detection time.

| Parameter | Value | Status |
|---|---|---|
| Hospital | 12 agents, 400,000 patients | Assumption |
| Lifecycle events visible per agent | 3 per year | Assumption |
| Harmful action per event | 0.5%, doubled to 1% under strong goals | Assumption |
| Injection attempts | 1 per agent-year | Assumption |
| Injection success | 5% (lab upper bound 94.4%) | Assumption |
| Records exposed per harmful action | about 9% of reachable records | Assumption |
| Access scope | 60% broad, 5% least privilege | Assumption |
| Approval gate | blocks 70% | Assumption |
| Coverage | 100% of agents behind least privilege and gates (paper); adjustable | Assumption |
| Prompt rules | multiply motive risk by 0.37 / 0.96 | From Anthropic's blackmail test |
| Cost | $250,000 fixed + $165 per record | Fixed assumed; per-record from IBM (all industries) |
| Detection time | 279 days; 30 with monitoring | 279 from IBM 2025 healthcare; 30 assumed |

## Run the Python version

```
pip install -r requirements.txt
python3 ai_insider_risk_sim.py --sensitivity --plot --out results
```

Options: `--coverage 0.9` (share of agents behind least privilege and gates; default 1, as in the paper), `--coverage-sweep` (writes `coverage_sweep.csv`), `--years 20000` (simulated hospital-years per scenario), `--seed 7`, `--out DIR`, `--sensitivity` (3x3 grid over harm probability and injection success, plus a weak-architecture stress test), `--plot` (writes the chart).

## Results at the defaults (seed 7, 20,000 years per scenario)

| Scenario | Any incident / yr | Reportable breach / yr | Records / yr | Mean annual loss |
|---|---|---|---|---|
| A. Baseline | 61% | 58% | 20,900 | $3.69M |
| B. Prompt rules only | 52% | 49% | 16,200 | $2.87M |
| C. Least privilege | 61% | 47% | 1,700 | $0.52M |
| D. + Approval gates | 25% | 18% | 550 | $0.16M |
| E. + Lifecycle and goal hygiene | 17% | 12% | 350 | $0.10M |
| F. + Agent monitoring | 17% | 12% | 350 | $0.08M |

Across the sensitivity grid, architecture controls beat prompt rules in 9 of 9 cells, and so does a deliberately weak architecture (30% access, gate blocks 30%). The extra saving from lifecycle and goal hygiene over approval gates ranges from 2% to 92%, so its value depends on how often an agent acts harmfully after a trigger, a probability nobody has measured in real deployments.

## Coverage: what if only some agents are behind the controls?

The paper's scenarios assume every agent is scoped and every irreversible action needs approval. A reader on LinkedIn pointed out that this is a best case, so the model now has a coverage parameter. Agents outside the controls keep broad access and have no gate. Prompt rules, lifecycle hygiene and monitoring stay organisation-wide.

| Agents behind least privilege and gates | Mean annual loss (D) | Cut vs baseline (D) | Cut vs baseline (F, full stack) |
|---|---|---|---|
| 100% | $0.16M | 96% | 98% |
| 90% | $0.52M | 86% | 93% |
| 75% | $1.04M | 72% | 86% |
| 50% | $1.87M | 49% | 76% |
| 25% | $2.83M | 23% | 64% |
| 0% | $3.69M | 0% | 53% |

At 90% coverage the gates cut simulated loss by about 86%, not 96%, because the 10% of agents left outside carry roughly 70% of the remaining loss. Approval gates stop beating prompt rules (22% cut) only when coverage falls to about a quarter of the fleet. Same caveat as everything else here: the parameters are invented, so read the shape of the curve, not the dollars.

The browser version uses a different random number generator, so its totals differ from these by a few percent. The ranking matches.

## Sources for the sourced parameters

- Anthropic, "Agentic misalignment: How LLMs could be insider threats" (June 2025): https://www.anthropic.com/news/agentic-misalignment
- Lee et al., "Vulnerability of large language models to prompt injection when providing medical advice," JAMA Network Open (Dec. 2025): https://pmc.ncbi.nlm.nih.gov/articles/PMC12717619/
- IBM, Cost of a Data Breach 2025 press release: https://newsroom.ibm.com/2025-07-30-ibm-report-13-of-organizations-reported-breaches-of-ai-models-or-applications,-97-of-which-reported-lacking-proper-ai-access-controls

## License

MIT. See [LICENSE](LICENSE).
