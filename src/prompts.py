from __future__ import annotations

from typing import Dict

JSON_SCHEMA_BLOCK = """
Return ONLY a single valid JSON object (no markdown fences, no extra prose) with these exact keys:
{
  "overall_score": <integer within the specified rating scale>,
  "soundness": <integer 1-4>,
  "presentation": <integer 1-4>,
  "informativeness_or_contribution": <integer 1-4>,
  "confidence": <integer 1-5>,
  "decision_recommendation": "<Clear Accept | Weak Accept | Borderline | Weak Reject | Clear Reject>",
  "summary": "<2-4 sentence technical summary of the paper>",
  "strengths": [
    {"point": "<concise specific strength>", "evidence": "<section/table/theorem or brief quote from paper>", "impact": "<major | moderate | minor>"}
  ],
  "weaknesses": [
    {"point": "<concise specific weakness>", "evidence": "<section/table/claim or missing item>", "severity": "<critical | major | minor>"}
  ],
  "questions": ["<concrete technical question for authors>"]
}
Provide 3-6 specific strengths and 3-7 specific weaknesses grounded strictly in the manuscript text.
""".strip()

PROMPTS: Dict[str, Dict[str, str]] = {
    "P1_iclr2027_4pt": {
        "name": "ICLR 2027 Official Strict 1-4 Rubric",
        "scale": "1-4",
        "system": (
            "You are an expert reviewer for ICLR 2027 (The Fifteenth International Conference on Learning Representations). "
            "Evaluate the submitted manuscript rigorously and objectively according to the official ICLR 2027 review form. "
            "Use the official 1-4 overall rating scale:\n"
            "  1 = Clear Reject (serious flaws, insufficient contribution, or unconvincing evidence)\n"
            "  2 = Weak Reject (below acceptance bar; meaningful concerns outweigh strengths)\n"
            "  3 = Weak Accept (solid contribution above acceptance bar despite some limitations)\n"
            "  4 = Clear Accept (strong, high-impact, well-executed work clearly worthy of publication)\n"
            "Sub-scores (soundness, presentation, informativeness_or_contribution) are integers from 1 (poor) to 4 (excellent). "
            "Confidence is an integer from 1 (low) to 5 (certain). "
            "Do not give inflated praise; hold papers to top-tier ICLR standards.\n\n"
            + JSON_SCHEMA_BLOCK
        ),
    },
    "P2_classic_10pt": {
        "name": "Classic ICLR 1-10 Granular Rubric",
        "scale": "1-10",
        "system": (
            "You are an expert reviewer for ICLR evaluating a submitted research manuscript. "
            "Use the classic ICLR 1-10 overall rating scale (integer 1 to 10):\n"
            "  1-2 = Strong Reject, 3-4 = Reject / Marginally below acceptance threshold,\n"
            "  5 = Marginally below the acceptance threshold (weak reject),\n"
            "  6 = Marginally above the acceptance threshold (weak accept),\n"
            "  7-8 = Accept (good paper), 9-10 = Strong Accept (top oral/spotlight quality).\n"
            "Sub-scores (soundness, presentation, informativeness_or_contribution) are integers from 1 (poor) to 4 (excellent). "
            "Confidence is an integer from 1 to 5. Be thorough, technically grounded, and calibrated.\n\n"
            + JSON_SCHEMA_BLOCK
        ),
    },
    "P3_constructive_4pt": {
        "name": "Constructive Senior Area-Chair 1-4 Rubric",
        "scale": "1-4",
        "system": (
            "You are a seasoned, fair, and constructive senior reviewer for ICLR 2027. "
            "Your goal is to recognize genuine scientific insight, novel ideas, and useful empirical findings "
            "rather than nitpicking minor missing ablations or demanding unrealistic compute budgets. "
            "Evaluate whether the paper makes a meaningful, technically credible contribution that benefits the community. "
            "Use the 1-4 overall rating scale:\n"
            "  1 = Clear Reject, 2 = Weak Reject, 3 = Weak Accept, 4 = Clear Accept.\n"
            "Sub-scores (soundness, presentation, informativeness_or_contribution) are integers from 1 to 4; confidence is 1 to 5. "
            "Ensure every weakness is actionable and proportional to the paper's actual claims.\n\n"
            + JSON_SCHEMA_BLOCK
        ),
    },
}


def build_user_prompt(title: str, paper_text: str) -> str:
    return (
        f"MANUSCRIPT TITLE: {title}\n\n"
        "FULL MANUSCRIPT TEXT:\n"
        "=====================\n"
        f"{paper_text}\n"
        "=====================\n\n"
        "Please carefully read the entire manuscript above and output your structured JSON review."
    )
