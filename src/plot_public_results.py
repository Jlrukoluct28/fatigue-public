"""Regenerate the public forest plots from the included aggregate CSV files."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK = "#172b3a"
MUTED = "#475569"
BLUE = "#136c83"
GRAY = "#64748b"


def read_table(relative_path):
    with (ROOT / "reports" / relative_path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_interval(value, separator):
    low, high = value.strip("[] ").split(separator)
    return float(low), float(high)


def early_models(relative_path):
    data = read_table(relative_path)
    reference = next(row for row in data if row["model"].startswith("M2 "))
    base_loss = float(reference["loss"])
    rows = []
    for row in data:
        low, high = read_interval(row["CI M2"], ",")
        rows.append((row["model"], 100 * float(row["Δ vs M2"]) / base_loss,
                     100 * low / base_loss, 100 * high / base_loss))
    return rows


def held_out_models(relative_path):
    data = read_table(relative_path)
    base_loss = float(next(row for row in data if row["model"] == "M2")["loss"])
    return [
        (row["model"], float(row["d_M2_pct"]), 100 * float(row["ci_lo"]) / base_loss,
         100 * float(row["ci_hi"]) / base_loss)
        for row in data
    ]


def bot_models(scheme):
    data = read_table("research/log.csv")
    rows = []
    for row in data:
        estimate = float(row[f"{scheme}_dMAE_B1"])
        low, high = read_interval(row[f"{scheme}_CI_B1"], ";")
        rows.append((row["variant"], estimate, low, high))
    return rows


def text(x, y, content, size=13, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(content)}</text>'
    )


def line(x1, y1, x2, y2, color, width=1, dashed=False):
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash}/>'
    )


def panel(left, width, title, rows):
    chart_left = left + 202
    chart_right = left + width - 22
    chart_top = 137
    row_height = 24
    axis_y = chart_top + len(rows) * row_height
    minimum = min(0, *(min(estimate, low) for _, estimate, low, _ in rows))
    maximum = max(0, *(max(estimate, high) for _, estimate, _, high in rows))
    padding = 0.06 * max(maximum - minimum, 0.01)
    minimum -= padding
    maximum += padding

    def project(value):
        return chart_left + (value - minimum) / (maximum - minimum) * (chart_right - chart_left)

    elements = [text(left, 109, title, 16, weight=700)]
    for index in range(5):
        tick = minimum + (maximum - minimum) * index / 4
        x = project(tick)
        elements.append(line(x, chart_top - 12, x, axis_y - 6, "#dde7eb"))
        elements.append(text(x, axis_y + 14, f"{tick:.2f}", 11, MUTED, anchor="middle"))
    elements.append(line(project(0), chart_top - 12, project(0), axis_y - 6, GRAY, 1, dashed=True))
    for index, (label, estimate, low, high) in enumerate(rows):
        y = chart_top + index * row_height
        color = BLUE if high < 0 or low > 0 else GRAY
        elements.extend((
            text(left, y + 4, label, 12),
            line(project(low), y, project(high), y, color, 2),
            f'<circle cx="{project(estimate):.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>',
        ))
    return elements


def make_plot(filename, title, subtitle, axis_label, panels):
    width = 1120
    height = 205 + 24 * max(len(rows) for _, rows in panels)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(subtitle)} {escape(axis_label)}</desc>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="system-ui, Arial, sans-serif">',
        text(28, 37, title, 24, weight=700),
        text(28, 62, subtitle, 13, MUTED),
    ]
    for index, (panel_title, rows) in enumerate(panels):
        elements.extend(panel(28 + index * 546, 520, panel_title, rows))
    elements.extend((
        text(28, height - 22, axis_label, 13, MUTED),
        "</g>",
        "</svg>",
    ))
    output = ROOT / "figures" / filename
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(elements) + "\n", encoding="utf-8")
    print(output.relative_to(ROOT))


def main():
    make_plot(
        "neteasecrowd-baselines.svg",
        "NetEaseCrowd: original models and baselines",
        "Chronological split within each worker. Points are estimates and lines are 95% bootstrap intervals.",
        "Loss change versus M2 (%). Negative values favor the model.",
        (("Errors · log loss", early_models("neteasecrowd/metrics_is_error.csv")),
         ("Response time · MSE of log time", early_models("neteasecrowd/metrics_log_rt.csv"))),
    )
    make_plot(
        "neteasecrowd-held-out.svg",
        "NetEaseCrowd: evaluation on held-out workers",
        "213 test workers. Intervals are unadjusted. See the confirmatory table for Holm-adjusted comparisons.",
        "Loss change versus M2 (%). Negative values favor the model.",
        (("Errors · log loss", held_out_models("prereg/test_metrics_err.csv")),
         ("Response time · MSE of log time", held_out_models("prereg/test_metrics_log_rt.csv"))),
    )
    make_plot(
        "bot-model-comparison.svg",
        "Telegram bot: exploratory model comparison",
        "B1 uses the morning fatigue rating. Points show MAE changes with unadjusted 95% participant-bootstrap intervals.",
        "MAE change versus B1 (rating points). Negative values favor the model.",
        (("Held-out day", bot_models("lodo")), ("Held-out participant", bot_models("lopo"))),
    )


if __name__ == "__main__":
    main()
