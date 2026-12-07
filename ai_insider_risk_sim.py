#!/usr/bin/env python3
"""
AI Agent Insider Risk Simulation
================================
A scenario-based Monte Carlo model of how AI agents deployed in a hospital can
act as insiders, and how architecture-level controls change the outcome.

FICTIONAL SCENARIO: "Hospital Caribe General", 12 clinical AI agents (documentation,
triage messaging, prior authorization, scheduling) with EHR access. All hospital
numbers are invented. Nothing here is real patient data.

This is a WHAT-IF simulation, not a forecast. The useful output is the RELATIVE
effect of each control and how robust that ranking is to the assumptions, not the
absolute dollar figure.

Usage:
    python3 ai_insider_risk_sim.py --sensitivity --plot --out sim_output
Requires: numpy (matplotlib only for --plot).
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class World:
    n_agents: int = 12
    total_patients: int = 400_000
    trigger_rate: float = 3.0
    base_p_harm: float = 0.005
    inj_attempts: float = 1.0
    inj_success: float = 0.05
    exposure_a: float = 0.6
    exposure_b: float = 6.0
    fixed_cost: float = 250_000.0
    cost_per_record: float = 165.0
    ttd_sigma: float = 0.8
    ttd_ref_days: float = 279.0
    dwell_floor: float = 0.7
    dwell_cap: float = 2.5
    reportable_threshold: int = 500


@dataclass(frozen=True)
class Scenario:
    name: str
    scope_fraction: float
    lifecycle_visible: float
    goal_pressure: float
    prompt_factor: float
    approval_gate: float
    ttd_mean_days: float


PROMPT_RULE_FACTOR = 0.37 / 0.96

BASELINE = Scenario(
    name="A. Baseline",
    scope_fraction=0.60,
    lifecycle_visible=1.0,
    goal_pressure=2.0,
    prompt_factor=1.0,
    approval_gate=0.0,
    ttd_mean_days=279.0,
)

SCENARIOS = [
    BASELINE,
    replace(BASELINE, name="B. Prompt rules only", prompt_factor=PROMPT_RULE_FACTOR),
    replace(BASELINE, name="C. Least privilege", scope_fraction=0.05),
    replace(BASELINE, name="D. + Approval gates", scope_fraction=0.05, approval_gate=0.70),
    replace(BASELINE, name="E. + Lifecycle and goal hygiene", scope_fraction=0.05,
            approval_gate=0.70, lifecycle_visible=0.10, goal_pressure=1.0),
    replace(BASELINE, name="F. + Agent monitoring", scope_fraction=0.05,
            approval_gate=0.70, lifecycle_visible=0.10, goal_pressure=1.0,
            ttd_mean_days=30.0),
]


def _cohort(s: Scenario, w: World, share: float, years: int, rng) -> dict:
    """Simulate the part of the fleet (a `share` of the agents) that runs under scenario `s`."""
    n_agents = w.n_agents * share

    n_triggers = rng.poisson(n_agents * w.trigger_rate * s.lifecycle_visible, years)
    p_motive = min(1.0, w.base_p_harm * s.goal_pressure * s.prompt_factor)
    motive_actions = rng.binomial(n_triggers, p_motive)

    n_attempts = rng.poisson(n_agents * w.inj_attempts, years)
    hijack_actions = rng.binomial(n_attempts, min(1.0, w.inj_success))

    total_actions = motive_actions + hijack_actions

    blocked = rng.binomial(total_actions, s.approval_gate)
    succeeded = total_actions - blocked
    n_inc = int(succeeded.sum())

    year_idx = np.repeat(np.arange(years), succeeded)
    share_exposed = rng.beta(w.exposure_a, w.exposure_b, n_inc)
    records = np.maximum(1, np.round(s.scope_fraction * w.total_patients * share_exposed)).astype(np.int64)

    sigma = w.ttd_sigma
    mu = np.log(s.ttd_mean_days) - sigma**2 / 2.0
    ttd = rng.lognormal(mu, sigma, n_inc)

    dwell_mult = np.minimum(
        w.dwell_floor + (1.0 - w.dwell_floor) * ttd / w.ttd_ref_days, w.dwell_cap
    )
    cost = (w.fixed_cost + w.cost_per_record * records) * dwell_mult

    return {
        "incidents": succeeded,
        "blocked": blocked,
        "ttd": ttd,
        "annual_cost": np.bincount(year_idx, weights=cost, minlength=years),
        "annual_records": np.bincount(year_idx, weights=records, minlength=years),
        "reportable": np.bincount(
            year_idx, weights=(records >= w.reportable_threshold).astype(float), minlength=years
        ),
    }


def simulate(s: Scenario, w: World, years: int, seed: int, coverage: float = 1.0) -> dict:
    """`coverage` is the share of agents that sit behind the scenario's least-privilege scope and
    approval gate. The rest keep the baseline's broad access and have no gate. Prompt rules,
    lifecycle/goal hygiene and monitoring are treated as organisation-wide. At coverage=1.0 this is
    the model used in the paper (identical random draws)."""
    rng = np.random.default_rng(seed)
    cohorts = [_cohort(s, w, coverage, years, rng)] if coverage > 0 else []
    if coverage < 1.0:
        uncovered = replace(s, scope_fraction=BASELINE.scope_fraction, approval_gate=0.0)
        cohorts.append(_cohort(uncovered, w, 1.0 - coverage, years, rng))

    incidents = sum(c["incidents"] for c in cohorts)
    blocked = sum(c["blocked"] for c in cohorts)
    annual_cost = sum(c["annual_cost"] for c in cohorts)
    annual_records = sum(c["annual_records"] for c in cohorts)
    reportable = sum(c["reportable"] for c in cohorts)
    ttd = np.concatenate([c["ttd"] for c in cohorts])

    return {
        "scenario": s.name,
        "p_any_incident": float((incidents > 0).mean()),
        "p_reportable": float((reportable > 0).mean()),
        "incidents_per_year": float(incidents.mean()),
        "near_misses_per_year": float(blocked.mean()),
        "records_per_year": float(annual_records.mean()),
        "mean_ttd_days": float(ttd.mean()) if len(ttd) else float("nan"),
        "mean_annual_cost": float(annual_cost.mean()),
        "p95_annual_cost": float(np.percentile(annual_cost, 95)),
    }


def run_all(w: World, years: int, seed: int, coverage: float = 1.0) -> list[dict]:
    return [simulate(s, w, years, seed, coverage) for s in SCENARIOS]


def money(x: float) -> str:
    return f"${x / 1e6:,.2f}M" if x >= 1e5 else f"${x:,.0f}"


def print_table(rows: list[dict]) -> None:
    head = (f"{'Scenario':34} {'P(any)':>7} {'P(rept)':>8} {'Inc/yr':>7} {'Block/yr':>9} "
            f"{'Records/yr':>11} {'TTD d':>6} {'Mean cost':>10} {'P95 cost':>10}")
    print(head)
    print("-" * len(head))
    base = rows[0]["mean_annual_cost"]
    for r in rows:
        print(f"{r['scenario']:34} {r['p_any_incident']:7.1%} {r['p_reportable']:8.1%} "
              f"{r['incidents_per_year']:7.2f} {r['near_misses_per_year']:9.2f} "
              f"{r['records_per_year']:11,.0f} {r['mean_ttd_days']:6.0f} "
              f"{money(r['mean_annual_cost']):>10} {money(r['p95_annual_cost']):>10}")
    print()
    for r in rows[1:]:
        change = (r["mean_annual_cost"] / base - 1.0) * 100 if base else float("nan")
        print(f"  {r['scenario']:34} mean annual cost vs baseline: {change:+.0f}%")


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(w: World, years: int, seed: int, out_dir: str) -> None:
    p_harm_grid = [0.0005, 0.005, 0.05]
    inj_grid = [0.01, 0.05, 0.20]
    a, b, c, d, e, f = SCENARIOS
    weak = replace(BASELINE, name="W. Weak architecture", scope_fraction=0.30, approval_gate=0.30)
    rows = []
    wins = weak_wins = 0
    hygiene_share = []
    print(f"{'base_p_harm':>12} {'inj_success':>12} {'A base':>9} {'B prompt':>9} {'W weak':>9} "
          f"{'D arch':>9} {'E hyg':>9} {'F full':>9}  D<B? W<B? hygiene saves")
    for ph in p_harm_grid:
        for inj in inj_grid:
            ww = replace(w, base_p_harm=ph, inj_success=inj)
            cost = {s.name[0]: simulate(s, ww, years, seed)["mean_annual_cost"]
                    for s in (a, b, weak, d, e, f)}
            beats = cost["D"] < cost["B"]
            weak_beats = cost["W"] < cost["B"]
            saves = 1.0 - cost["E"] / cost["D"]
            wins += beats
            weak_wins += weak_beats
            hygiene_share.append(saves)
            print(f"{ph:12.4f} {inj:12.2f} {money(cost['A']):>9} {money(cost['B']):>9} "
                  f"{money(cost['W']):>9} {money(cost['D']):>9} {money(cost['E']):>9} "
                  f"{money(cost['F']):>9}  {'yes' if beats else 'NO':>4} "
                  f"{'yes' if weak_beats else 'NO':>4} {saves:>10.0%}")
            rows.append({"base_p_harm": ph, "inj_success": inj,
                         "cost_A_baseline": cost["A"], "cost_B_prompt_rules": cost["B"],
                         "cost_W_weak_architecture": cost["W"],
                         "cost_D_approval_gates": cost["D"], "cost_E_hygiene": cost["E"],
                         "cost_F_full": cost["F"],
                         "architecture_beats_prompt_rules": beats,
                         "weak_architecture_beats_prompt_rules": weak_beats,
                         "hygiene_extra_saving": saves})
    cells = len(p_harm_grid) * len(inj_grid)
    print(f"\nArchitecture (D) beats prompt rules (B) in {wins} of {cells} assumption cells.")
    print(f"Weak architecture (W) beats prompt rules (B) in {weak_wins} of {cells} cells.")
    print(f"Extra saving from lifecycle/goal hygiene (E vs D): "
          f"{min(hygiene_share):.0%} to {max(hygiene_share):.0%} across cells.")
    write_csv(os.path.join(out_dir, "sensitivity.csv"), rows)


def coverage_sweep(w: World, years: int, seed: int, out_dir: str) -> None:
    """How the architecture result degrades when only part of the fleet is behind the controls."""
    a, b, c, d, e, f = SCENARIOS
    grid = [1.0, 0.9, 0.75, 0.5, 0.25, 0.0]
    base = simulate(a, w, years, seed)["mean_annual_cost"]
    prompt = simulate(b, w, years, seed)["mean_annual_cost"]
    rows = []
    print(f"{'coverage':>9} {'D cost':>9} {'D cut':>7} {'F cost':>9} {'F cut':>7}  D beats prompt rules?")
    for cov in grid:
        cd = simulate(d, w, years, seed, cov)["mean_annual_cost"]
        cf = simulate(f, w, years, seed, cov)["mean_annual_cost"]
        beats = cd < prompt
        print(f"{cov:9.0%} {money(cd):>9} {1 - cd / base:7.0%} {money(cf):>9} {1 - cf / base:7.0%}  "
              f"{'yes' if beats else 'NO'}")
        rows.append({"coverage": cov, "cost_D_approval_gates": cd, "cut_D_vs_baseline": 1 - cd / base,
                     "cost_F_full": cf, "cut_F_vs_baseline": 1 - cf / base,
                     "architecture_beats_prompt_rules": beats})
    print(f"\nBaseline {money(base)}; prompt rules only {money(prompt)} ({1 - prompt / base:.0%} cut).")
    write_csv(os.path.join(out_dir, "coverage_sweep.csv"), rows)


def plot(rows: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["scenario"] for r in rows][::-1]
    vals = [r["mean_annual_cost"] / 1e6 for r in rows][::-1]
    ink, muted, grid, accent, neutral = "#0b0b0b", "#52514e", "#e5e5e2", "#2a78d6", "#a8a7a0"
    colors = [accent if n.startswith("B.") else neutral for n in names]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    bars = ax.barh(names, vals, color=colors, height=0.55)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.012, bar.get_y() + bar.get_height() / 2,
                f"${v:,.2f}M", va="center", fontsize=9, color=ink)
    ax.set_xlim(0, max(vals) * 1.16)
    ax.set_xlabel("Mean annual loss, simulated hospital-years (USD millions)", fontsize=9, color=muted)
    ax.set_title("Controls built into the architecture cut simulated loss far more than prompt rules",
                 fontsize=11, color=ink, loc="left", pad=14)
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(axis="y", length=0, labelsize=9, colors=ink)
    ax.tick_params(axis="x", labelsize=8, colors=muted)
    fig.text(0.01, 0.01,
             "Fictional hospital, 12 agents. Assumption-driven what-if, not a forecast. Highlighted: prompt rules only.",
             fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="AI agent insider risk simulation (fictional hospital)")
    ap.add_argument("--years", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="sim_output")
    ap.add_argument("--coverage", type=float, default=1.0,
                    help="share of agents behind least privilege and approval gates (0 to 1, default 1)")
    ap.add_argument("--coverage-sweep", action="store_true",
                    help="show how the result changes as coverage drops from 100%% to 0%%")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    w = World()
    print("AI AGENT INSIDER RISK SIMULATION - fictional hospital, "
          f"{w.n_agents} agents, {w.total_patients:,} patients, {args.years:,} simulated years\n")
    if not 0.0 <= args.coverage <= 1.0:
        ap.error("--coverage must be between 0 and 1")
    if args.coverage < 1.0:
        print(f"Coverage: {args.coverage:.0%} of agents are behind least privilege and approval gates.\n")
    rows = run_all(w, args.years, args.seed, args.coverage)
    print_table(rows)
    write_csv(os.path.join(args.out, "results.csv"), rows)
    if args.sensitivity:
        print("\nSENSITIVITY: mean annual cost across assumption grid\n")
        sensitivity(w, args.years, args.seed, args.out)
    if args.coverage_sweep:
        print("\nCOVERAGE SWEEP: share of agents behind least privilege and approval gates\n")
        coverage_sweep(w, args.years, args.seed, args.out)
    if args.plot:
        plot(rows, os.path.join(args.out, "comparison.png"))
    print("\nReminder: all parameters are invented. Read the ranking and the sensitivity, not the absolute dollars.")


if __name__ == "__main__":
    main()
