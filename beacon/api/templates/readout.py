"""The HTML readout.

Rendered from plain Python rather than a template engine: the whole page is one
file with no Jinja dependency, no template search path to get wrong inside a
container, and no CDN request -- which matters because the deployed Container App
should render identically with no egress at all.

The page is built around one editorial decision: **the SRM verdict either
replaces the metrics or it is not shown at all.** There is no version of this
page that displays a red banner above a table of effect sizes, because that page
would be read as a table of effect sizes. When randomisation is broken the
metrics are simply not there, and what fills the space is the diagnosis and what
to do about it.
"""

import html

CSS = """
*, *::before, *::after { box-sizing: border-box; }
:root {
  --bg: #f7f8fa; --panel: #ffffff; --ink: #14161a; --muted: #6b7280;
  --line: #e5e7eb; --accent: #2563eb; --good: #047857; --good-bg: #ecfdf5;
  --bad: #b91c1c; --bad-bg: #fef2f2; --warn: #92400e; --warn-bg: #fffbeb;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117; --panel: #161b22; --ink: #e6edf3; --muted: #8b949e;
    --line: #30363d; --accent: #58a6ff; --good: #3fb950; --good-bg: #0d2818;
    --bad: #f85149; --bad-bg: #2d1214; --warn: #d29922; --warn-bg: #2b2411;
  }
}
body {
  margin: 0; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
.wrap { max-width: 1020px; margin: 0 auto; }
a { color: var(--accent); }
h1 { font-size: 1.5rem; margin: 0 0 .25rem; letter-spacing: -0.01em; }
h2 { font-size: .8rem; text-transform: uppercase; letter-spacing: .08em;
     color: var(--muted); margin: 2rem 0 .75rem; font-weight: 600; }
.sub { color: var(--muted); margin: 0 0 1.5rem; }
.panel { background: var(--panel); border: 1px solid var(--line);
         border-radius: 10px; padding: 1.1rem 1.25rem; }
.verdict { display: inline-block; padding: .2rem .6rem; border-radius: 999px;
           font-size: .75rem; font-weight: 700; letter-spacing: .04em; }
.v-sig { background: var(--good-bg); color: var(--good); }
.v-null { background: var(--bg); color: var(--muted); border: 1px solid var(--line); }
.v-blocked { background: var(--bad-bg); color: var(--bad); }
.v-interim { background: var(--warn-bg); color: var(--warn); }
.grid { display: grid; gap: .75rem; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); }
.stat { background: var(--panel); border: 1px solid var(--line);
        border-radius: 10px; padding: .8rem .9rem; }
.stat .k { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em;
           color: var(--muted); }
.stat .v { font-size: 1.35rem; font-weight: 650; font-family: var(--mono);
           margin-top: .15rem; letter-spacing: -0.02em; }
.stat .n { font-size: .75rem; color: var(--muted); }
.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px;
          background: var(--panel); }
table { border-collapse: collapse; width: 100%; min-width: 720px; }
th, td { padding: .6rem .8rem; text-align: right; border-bottom: 1px solid var(--line);
         white-space: nowrap; }
th { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em;
     color: var(--muted); font-weight: 600; }
th:first-child, td:first-child { text-align: left; }
tbody tr:last-child td { border-bottom: none; }
td.num { font-family: var(--mono); font-size: .85rem; }
tr.primary td { background: color-mix(in srgb, var(--accent) 6%, transparent); }
tr.primary td:first-child::after { content: " primary"; font-size: .65rem;
  color: var(--accent); text-transform: uppercase; letter-spacing: .05em; }
tr.derived td:first-child { padding-left: 1.6rem; color: var(--muted); }
.yes { color: var(--good); font-weight: 650; }
.no { color: var(--muted); }
.note { border-left: 3px solid var(--line); padding: .6rem 0 .6rem .9rem;
        color: var(--muted); font-size: .88rem; margin: .9rem 0; }
.note.bad { border-color: var(--bad); background: var(--bad-bg); color: var(--ink);
            border-radius: 0 8px 8px 0; padding: .9rem 1rem; }
.note.warn { border-color: var(--warn); background: var(--warn-bg); color: var(--ink);
             border-radius: 0 8px 8px 0; padding: .9rem 1rem; }
code { font-family: var(--mono); font-size: .85em;
       background: color-mix(in srgb, var(--muted) 14%, transparent);
       padding: .1rem .3rem; border-radius: 4px; }
.foot { margin-top: 2.5rem; color: var(--muted); font-size: .8rem;
        border-top: 1px solid var(--line); padding-top: 1rem; }
ul.exp { list-style: none; padding: 0; margin: 0; }
ul.exp li { border-bottom: 1px solid var(--line); padding: .9rem 0;
            display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
ul.exp li:last-child { border-bottom: none; }
ul.exp .name { font-weight: 600; }
ul.exp .hyp { color: var(--muted); font-size: .85rem; margin-top: .15rem; }
"""

VERDICT_CLASS = {
    "SIGNIFICANT": "v-sig",
    "NOT_SIGNIFICANT": "v-null",
    "BLOCKED_SRM": "v-blocked",
    "INTERIM": "v-interim",
    "NO_DATA": "v-null",
}

VERDICT_LABEL = {
    "SIGNIFICANT": "Significant",
    "NOT_SIGNIFICANT": "No significant effect",
    "BLOCKED_SRM": "Blocked — sample ratio mismatch",
    "INTERIM": "Interim look",
    "NO_DATA": "No data",
}

# How each metric is displayed: (label, is_rate)
METRIC_LABELS = {
    "purchase_rate": ("Purchase rate", True),
    "signup_rate": ("Signup rate", True),
    "click_rate": ("Click rate", True),
    "revenue_per_user": ("Revenue per user", False),
    "revenue_per_user_cuped": ("Revenue per user (CUPED)", False),
    "avg_order_value": ("Average order value", False),
}


def _esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_esc(title)}</title><style>{CSS}</style></head>"
        f"<body><div class='wrap'>{body}</div></body></html>"
    )


def _verdict_pill(verdict: str) -> str:
    return (
        f"<span class='verdict {VERDICT_CLASS.get(verdict, 'v-null')}'>"
        f"{_esc(VERDICT_LABEL.get(verdict, verdict))}</span>"
    )


def _fmt(value: float, is_rate: bool, signed: bool = False) -> str:
    if value is None:
        return "&mdash;"
    if is_rate:
        return f"{value * 100:+.3f}pp" if signed else f"{value * 100:.3f}%"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _metric_rows(readout) -> str:
    rows = []
    for metric in readout.metrics:
        label, is_rate = METRIC_LABELS.get(metric.metric, (metric.metric, False))
        classes = []
        if metric.metric == readout.primary_metric:
            classes.append("primary")
        if metric.metric.endswith("_cuped"):
            classes.append("derived")
        verdict = (
            "<span class='yes'>yes</span>" if metric.significant else "<span class='no'>no</span>"
        )
        rows.append(
            f"<tr class='{' '.join(classes)}'>"
            f"<td>{_esc(label)}</td>"
            f"<td class='num'>{_fmt(metric.control_value, is_rate)}</td>"
            f"<td class='num'>{_fmt(metric.treatment_value, is_rate)}</td>"
            f"<td class='num'>{_fmt(metric.absolute_effect, is_rate, signed=True)}</td>"
            f"<td class='num'>[{_fmt(metric.ci_low, is_rate, signed=True)}, "
            f"{_fmt(metric.ci_high, is_rate, signed=True)}]</td>"
            f"<td class='num'>{metric.p_value:.4f}</td>"
            f"<td class='num'>{metric.q_value:.4f}</td>"
            f"<td>{verdict}</td></tr>"
        )
    return "".join(rows)


def render_readout(readout) -> str:
    name = getattr(readout, "name", None) or readout.experiment_id
    hypothesis = getattr(readout, "hypothesis", None)

    head = (
        f"<h1>{_esc(name)}</h1>"
        f"<p class='sub'><code>{_esc(readout.experiment_id)}</code> &middot; "
        f"{readout.n_users:,} users &middot; {_verdict_pill(readout.verdict)}</p>"
    )
    if hypothesis:
        head += f"<p class='note'>{_esc(hypothesis)}</p>"

    srm = readout.srm
    allocation = " / ".join(f"{arm} {n:,}" for arm, n in sorted(readout.allocation.items()))

    # --- The refusal path: no metrics, only the diagnosis ---------------------
    if readout.blocked:
        expected = " / ".join(f"{arm} {n:,.0f}" for arm, n in sorted(srm.expected.items()))
        body = (
            head
            + "<div class='note bad'><strong>No readout was produced.</strong><br>"
            "Assignment failed the sample ratio mismatch check, so the two arms are not "
            "comparable populations and every metric computed from them would be "
            "measuring the selection bug as well as the treatment. Metrics are withheld "
            "rather than shown with a caveat, because a caveat beside an effect size "
            "loses to the effect size.</div>"
            "<h2>Diagnosis</h2><div class='grid'>"
            f"<div class='stat'><div class='k'>Observed</div><div class='v' "
            f"style='font-size:1rem'>{_esc(allocation)}</div></div>"
            f"<div class='stat'><div class='k'>Expected</div><div class='v' "
            f"style='font-size:1rem'>{_esc(expected)}</div></div>"
            f"<div class='stat'><div class='k'>Chi-square</div>"
            f"<div class='v'>{srm.chi_square:.1f}</div></div>"
            f"<div class='stat'><div class='k'>p-value</div>"
            f"<div class='v'>{srm.p_value:.2e}</div>"
            f"<div class='n'>threshold {srm.alpha}</div></div>"
            f"<div class='stat'><div class='k'>Max deviation</div>"
            f"<div class='v'>{srm.max_deviation_pct:.2f}pp</div></div>"
            "</div>"
            "<div class='note'>Usual causes, in the order worth checking: a variant that "
            "fails to load for some clients and drops those users before they are "
            "recorded; a redirect or bot filter applied to one arm only; assignment "
            "evaluated more than once per user; or an experiment restarted without "
            "clearing prior assignments. Note that the bias is rarely neutral -- users "
            "lost to a slow-loading variant are exactly the users least likely to "
            "convert, so the broken arm tends to look better.</div>"
        )
        return _page(f"{name} — blocked", body + _footer(readout))

    # --- The normal path ------------------------------------------------------
    primary = readout.metric(readout.primary_metric)
    cuped = readout.cuped.get("revenue_per_user")
    power = readout.power

    tiles = [
        ("Primary effect", _fmt(primary.absolute_effect, True, signed=True),
         f"{primary.relative_effect:+.1%} relative"),
        ("95% interval", f"[{_fmt(primary.ci_low, True, True)}, {_fmt(primary.ci_high, True, True)}]",
         "on the absolute effect"),
        ("p / q", f"{primary.p_value:.3f} / {primary.q_value:.3f}",
         "raw / after Benjamini-Hochberg"),
        ("Allocation", allocation.replace(" / ", " · "),
         f"SRM p={srm.p_value:.3f} — balanced"),
    ]
    if power:
        tiles.append(
            ("Detectable at 80%", f"{power.absolute_mde * 100:.3f}pp",
             f"{power.relative_mde:.1%} relative")
        )
    if cuped:
        tiles.append(
            ("CUPED", f"-{cuped.variance_reduction_pct:.1f}%",
             f"variance, r={cuped.correlation:.2f}")
        )

    tile_html = "".join(
        f"<div class='stat'><div class='k'>{_esc(k)}</div>"
        f"<div class='v'>{v}</div><div class='n'>{_esc(n)}</div></div>"
        for k, v, n in tiles
    )

    body = head + f"<div class='grid'>{tile_html}</div>"

    if readout.peeking:
        body += f"<div class='note warn'>{_esc(readout.peeking.message)}</div>"

    body += (
        "<h2>Metrics</h2><div class='scroll'><table><thead><tr>"
        "<th>Metric</th><th>Control</th><th>Treatment</th><th>Effect</th>"
        "<th>95% CI</th><th>p</th><th>q</th><th>Significant</th>"
        f"</tr></thead><tbody>{_metric_rows(readout)}</tbody></table></div>"
    )

    body += (
        "<div class='note'><strong>Reading this table.</strong> "
        f"Significance follows <code>q</code>, not <code>p</code>: "
        f"{len(readout.metrics)} metrics are evaluated together, and at &alpha;=0.05 the "
        "chance that at least one null metric trips is far above 5%. Benjamini-Hochberg "
        "controls the share of flagged metrics that are false rather than the chance of "
        "any false flag at all, which is the guarantee that matches how a readout is used."
        "</div>"
    )

    if power and primary.absolute_effect is not None:
        if abs(primary.absolute_effect) < power.absolute_mde and not primary.significant:
            body += (
                "<div class='note warn'><strong>Underpowered, not null.</strong> "
                f"The observed effect ({_fmt(primary.absolute_effect, True, True)}) is smaller "
                f"than the smallest effect this sample could reliably detect "
                f"({power.absolute_mde * 100:.3f}pp at 80% power). A non-significant result "
                "here is an absence of evidence, not evidence of absence -- reporting it as "
                "&ldquo;no effect&rdquo; would be a stronger claim than the data supports."
                "</div>"
            )

    if cuped:
        body += (
            "<h2>Variance reduction</h2>"
            f"<div class='note'>CUPED cut the variance of revenue per user by "
            f"<strong>{cuped.variance_reduction_pct:.1f}%</strong> using pre-experiment "
            f"revenue as a covariate (&theta;={cuped.theta:.4f}, r={cuped.correlation:.3f}). "
            "That is equivalent to running the experiment roughly "
            f"{1 / max(1 - cuped.variance_reduction_pct / 100, 1e-9):.2f}&times; longer, at no "
            "cost. The reduction is bounded by r&sup2;, which is why a metric dominated by "
            "users who never purchased -- most of them -- gains less than one measured on "
            "purchasers alone.</div>"
        )

    return _page(name, body + _footer(readout))


def _footer(readout) -> str:
    return (
        "<div class='foot'>"
        f"Generated {_esc(readout.generated_at)} UTC &middot; &alpha;={readout.alpha} &middot; "
        f"<a href='/experiments/{_esc(readout.experiment_id)}/readout'>JSON</a> &middot; "
        f"<a href='/experiments/{_esc(readout.experiment_id)}/mde'>power</a> &middot; "
        "<a href='/'>all experiments</a> &middot; <a href='/docs'>API docs</a>"
        "</div>"
    )


def render_index(experiments: list) -> str:
    if not experiments:
        body = (
            "<h1>Beacon</h1><p class='sub'>No experiments loaded yet.</p>"
            "<div class='note'>Seed the demo data:<br><br>"
            "<code>python scripts/seed_demo.py</code></div>"
        )
        return _page("Beacon", body)

    items = "".join(
        "<li><div><div class='name'>"
        f"<a href='/experiments/{_esc(e['experiment_id'])}/readout.html'>{_esc(e['name'])}</a>"
        f"</div><div class='hyp'>{_esc(e['hypothesis'] or '')}</div></div>"
        f"<div style='text-align:right'>{_verdict_pill(e['verdict'])}"
        f"<div class='hyp'>{e['n_users']:,} users</div></div></li>"
        for e in experiments
    )
    body = (
        "<h1>Beacon</h1>"
        "<p class='sub'>Product experimentation readouts &mdash; SRM detection, CUPED, "
        "sequential guardrails, and Benjamini-Hochberg correction.</p>"
        f"<div class='panel'><ul class='exp'>{items}</ul></div>"
        "<div class='foot'><a href='/docs'>API docs</a> &middot; "
        "<a href='/health'>health</a> &middot; <a href='/ops/quality'>data quality</a></div>"
    )
    return _page("Beacon", body)
