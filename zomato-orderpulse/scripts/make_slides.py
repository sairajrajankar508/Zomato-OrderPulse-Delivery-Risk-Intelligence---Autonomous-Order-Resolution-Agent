"""Builds reports/OrderPulse_review.pptx from the metrics files."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main() -> None:
    """Write an 11-slide review deck."""
    model, rag, agent, load = (
        json.loads((REPORTS / f"{n}.json").read_text("utf-8"))
        for n in ("model_metrics", "rag_metrics", "agent_metrics", "load_test")
    )
    test, business, injection = model["test"], agent["business"], agent["injection"]
    lightgbm = model["baselines"]["lightgbm"]["test"]
    slides: list[tuple[str, list[str], str | None]] = [
        (
            "The problem",
            [
                "Support reacts after the customer complains",
                "Compensation is slow, inconsistent and open to abuse",
            ],
            None,
        ),
        (
            "OrderPulse",
            [
                "Network decides how risky an order is",
                "Policy decides what is allowed",
                "Agent decides how to act and how to say it",
            ],
            None,
        ),
        (
            "Data",
            [
                "Public Kaggle food-delivery orders plus five synthetic tables",
                "Leak-free rolling features, time-based 70/15/15 split",
                "ETA coefficient changed from 2.6 to 0.6 min/km to get ~18% breaches",
            ],
            None,
        ),
        (
            "Model results (test)",
            [
                f"MAE {test['mae']:.2f} min, RMSE {test['rmse']:.2f}",
                f"PR-AUC {test['pr_auc']:.3f}, F1 {test['f1']:.3f}",
                f"LightGBM is better: MAE {lightgbm['mae']:.2f}, PR-AUC {lightgbm['pr_auc']:.3f}",
            ],
            "pr_curve.png",
        ),
        (
            "Calibration",
            [
                f"ECE {model['ece_before']:.3f} → {model['ece_after']:.3f}",
                f"Temperature {model['temperature']:.2f} after removing the pos_weight shift",
            ],
            "reliability.png",
        ),
        (
            "Business threshold",
            [
                f"τ* = {model['savings'][1]['tau']}",
                f"Savings {model['savings'][1]['savings_pct']:.0f}% on the spec's cost model",
                f"Sensitivity ±30%: {model['savings'][0]['savings_pct']:.0f}% to {model['savings'][2]['savings_pct']:.0f}%",
            ],
            "cost_curve.png",
        ),
        (
            "Retrieval and agent",
            [
                f"Recall@3 {max(r['recall_at_3'] for r in rag['table']):.2f}",
                f"Tool-call accuracy {agent['tool_call_accuracy']:.0%} on {agent['cases']} cases",
                "Offline rule planner; no real LLM evaluated",
            ],
            None,
        ),
        (
            "Safety",
            [
                f"Refund leakage ₹{agent['refund_leakage_inr']}",
                f"Listed attacks blocked {injection['block_rate']:.0%}; "
                f"unseen paraphrases {injection['held_out_block_rate']:.0%}",
                "Ceiling is computed in code and is cumulative per order",
            ],
            None,
        ),
        (
            "Latency",
            [
                f"/risk/score P95 {load['score_sequential']['p95_ms']:.0f} ms",
                f"/agent/resolve P95 {load['resolve_50_users']['p95_ms']:.0f} ms at 50 users",
            ],
            None,
        ),
        (
            "Refund cost estimate",
            [
                f"₹{business['baseline_cost_per_1000_orders']:.0f} → ₹{business['orderpulse_cost_per_1000_orders']:.0f} per 1,000 orders",
                "Depends on assumed flat credit and handling cost",
                "CSAT not measured",
            ],
            None,
        ),
        (
            "Limitations and next steps",
            [
                "Synthetic text data, author-written policy and labels",
                "Evaluate a real LLM and get independent labels",
                "Add order-time features with real signal",
            ],
            None,
        ),
    ]
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    for title, bullets, figure in slides:
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = title
        width = Inches(6.2 if figure else 11.5)
        frame = slide.shapes.add_textbox(Inches(0.8), Inches(1.9), width, Inches(4.8)).text_frame
        frame.word_wrap = True
        for i, text in enumerate(bullets):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.text = "• " + text
            paragraph.font.size = Pt(24)
            paragraph.space_after = Pt(16)
        if figure:
            slide.shapes.add_picture(
                str(REPORTS / "figures" / figure), Inches(7.3), Inches(1.9), width=Inches(5.4)
            )
    deck.save(REPORTS / "OrderPulse_review.pptx")


if __name__ == "__main__":
    main()
