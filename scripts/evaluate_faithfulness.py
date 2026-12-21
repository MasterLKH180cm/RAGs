# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["ragas==0.4.4", "openai>=2,<4"]
# ///
"""Run a local Ragas claim-support audit with an explicit loopback-only model."""
import asyncio
import json
import os
import time

if __package__:
    from .score_ragas import faithfulness
else:
    from score_ragas import faithfulness


def cases():
    for question, evidence, unsupported in (
        ("What is the return window?", "The return window is 14 days.", "The return window is 30 days."),
        ("Where is the depot?", "The depot is in Taipei.", "The depot is in Tokyo."),
        ("保固期限多久？", "保固期限為兩年。", "保固期限為五年。"),
    ):
        for expected, answer in ((True, evidence), (False, unsupported)):
            yield question, {"answer": answer, "outcome": "success", "supported": True,
                             "citations": [{"text": evidence}]}, expected
    yield "When does it close?", {"supported": False, "outcome": "insufficient_evidence"}, None


async def audit(judge):
    rows = []
    for question, result, expected in cases():
        start = time.monotonic()
        try:
            value = await faithfulness(question, result, judge=judge, timeout_seconds=150)
            outcome = "abstained" if value is None else "scored"
        except Exception as exc:
            value, outcome = None, type(exc).__name__
        rows.append({"expected_support": expected, "faithfulness": value,
                     "unsupported_claim_fraction": None if value is None else round(1 - value, 6),
                     "status": outcome, "seconds": round(time.monotonic() - start, 3)})
    classified = [r for r in rows if r["status"] == "scored" and r["expected_support"] is not None]
    return {"synthetic": True, "rows": rows, "scored": len(classified),
            "correct": sum((r["faithfulness"] >= 0.5) == r["expected_support"] for r in classified),
            "expected_abstention": rows[-1]["status"] == "abstained"}


async def main():
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    import httpx
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    model = "qwen/Qwen3-1.7B"
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as http:
        client = AsyncOpenAI(api_key="local-only", base_url="http://127.0.0.1:18081/v1",
                             max_retries=0, timeout=90, http_client=http)
        judge = llm_factory(model, provider="openai", client=client, temperature=0, max_tokens=256)
        report = await audit(judge)
    print(json.dumps({"model": model, **report}, allow_nan=False))
    if report["scored"] != 6 or report["correct"] != 6 or not report["expected_abstention"]:
        raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(main())
