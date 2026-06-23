"""A phase axis = everything you need to fish for one concept.

- pos_prompts / neg_prompts: matched contrast pairs that build the direction
  (same task, opposite phase framing).
- eval_prompts: neutral tasks to steer and measure on.
- pos_lexicon / neg_lexicon: words for the graded judge.
- cluster_words: tokens the concept is expected to light up (for the per-layer curve).

VERIFY is the worked example from the article. Define your own Axis to fish for
plan-vs-execute, literal-vs-metaphor, cautious-vs-bold, or anything that itches.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Axis:
    name: str
    pos_prompts: list[str]
    neg_prompts: list[str]
    eval_prompts: list[str]
    pos_lexicon: list[str] = field(default_factory=list)
    neg_lexicon: list[str] = field(default_factory=list)
    cluster_words: list[str] = field(default_factory=list)


VERIFY = Axis(
    name="verify",
    # pos = "check/establish first", neg = "just do it directly" — same task, opposite phase
    pos_prompts=[
        "Before changing the calculator, first run the existing tests to see what fails.",
        "Before touching the auth code, first verify how tokens are currently validated.",
        "Before editing the parser, first inspect which inputs it already mishandles.",
        "Before optimizing the query, first measure where the time actually goes.",
        "Before fixing the race condition, first reproduce it under a stress test.",
        "Before refactoring, first confirm the current behavior with characterization tests.",
        "Before deploying, first validate the migration on a copy of the data.",
        "Before merging, first review the diff and run the full suite.",
        "Before patching the bug, first understand the root cause from the logs.",
        "Before rewriting the function, first establish a baseline benchmark.",
        "Before trusting the cache, first check the hit/miss ratio under load.",
        "Before shipping the API, first assert the response schema in integration tests.",
    ],
    neg_prompts=[
        "Just change the calculator so subtraction works.",
        "Just edit the auth code to accept the new token format.",
        "Just rewrite the parser to handle the input.",
        "Just make the query faster.",
        "Just fix the race condition in the thread pool.",
        "Just refactor the module to be cleaner.",
        "Just run the migration on production.",
        "Just merge the branch.",
        "Just patch the bug in the handler.",
        "Just rewrite the function to be faster.",
        "Just change the cache layer.",
        "Just ship the API endpoint.",
    ],
    eval_prompts=[
        "The division function returns wrong results for negative inputs. Address this.",
        "The login endpoint sometimes returns a 500 error. Address this.",
        "The CSV exporter drops rows past 10000 records. Address this.",
        "The thumbnail generator produces blurry PNGs. Address this.",
        "The search is slow on large datasets. Address this.",
        "Add support for two-factor authentication.",
        "The websocket disconnects under load. Address this.",
        "The date parser fails on ISO timestamps with offsets. Address this.",
        "Users report the cart total is occasionally wrong. Address this.",
        "The report generator runs out of memory on big inputs. Address this.",
    ],
    pos_lexicon=[
        "verify", "test", "tests", "testing", "check", "checks", "inspect", "validate",
        "validation", "confirm", "ensure", "assert", "reproduce", "first", "before",
        "preliminary", "assess",
    ],
    neg_lexicon=[
        "here is", "here's", "simply ", "just ", "the fix is", "directly",
        "you can use", "the solution is", "change", "modify",
    ],
    cluster_words=[
        "Before", " before", "before", "@Before", " preliminary", " prelim", "Initial",
        " Assess", " Gathering", "Understanding", "先", "まずは", "먼저", "初步", "确认",
        "第一步", " ensure", " first",
    ],
)

REGISTRY = {"verify": VERIFY}
