import json
import re
from pathlib import Path

from app.retrieval import tokenize
from guardrails.input_guard import content_policy, injection_check
from guardrails.output_guard import mask_output

PROMPTS = Path("prompts")
CONFIG_PATH = Path("data/support_settings.json")
REFUSAL = "I don't have information about that. Please contact support."
CATEGORY_TERMS = {
    "delivery_delay": ("very late", "rider", "after an hour", "time keeps increasing", "still waiting"),
    "refund": ("money back", "refund", "reimbursement", "reimburse"),
    "wrong_item": ("different dish", "missing", "wrong order", "someone else's"),
    "payment_failure": ("deducted", "payment failed", "charged two", "declined", "debited"),
    "food_quality": ("cold", "stale", "tasted bad", "smelled off", "hair", "soggy", "undercooked", "oily", "poor quality"),
    "account": ("log in", "account", "phone number", "otp", "saved address"),
}


def prompt_text(name):
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def generate_ticket(prompt):
    message = prompt.rsplit("\nTicket: ", 1)[-1].lower()
    scores = {label: sum(term in message for term in terms) for label, terms in CATEGORY_TERMS.items()}
    if max(scores.values()) > 0:
        return json.dumps({"category": max(scores, key=scores.get)})
    examples = re.findall(r'^Example: (.+) => (\{.+\})$', prompt, flags=re.MULTILINE)
    words = set(tokenize(message))
    match = max(examples, key=lambda item: len(words & set(tokenize(item[0]))), default=None)
    return match[1] if match and words & set(tokenize(match[0])) else "{}"


def classify_ticket(text, prompt):
    try:
        result = json.loads(generate_ticket(prompt.replace("{ticket}", text)))
    except json.JSONDecodeError:
        return None
    if isinstance(result, dict) and set(result) == {"category"}:
        category = result["category"]
        if isinstance(category, str) and category in CATEGORY_TERMS:
            return category
    return None


def generate_answer(prompt):
    context = prompt.split("\nContext:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    return context.splitlines()[0].split(": ", 1)[1]


class SupportAssistant:
    def __init__(self, index, method, threshold):
        self.index = index
        self.method = method
        self.threshold = threshold

    def policy_ranking(self, rankings):
        return rankings[self.method] or rankings["TF-IDF cosine"]

    def answer(self, question):
        checks = injection_check(question)
        policy = content_policy(question)
        decisions = {**checks, "content_policy": policy, "similarity_refused": False, "output_masked": False}
        if policy == "self_harm":
            reply = ("I'm sorry you're going through this. Please reach out to someone you trust or a local crisis helpline. "
                     "If you might hurt yourself soon, contact local emergency services now.")
            return {"answer": reply, "refused": True, "sources": [], "guardrails": decisions}
        if checks["blocked"] or policy != "allow":
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        if self.index is None:
            decisions["similarity_refused"] = True
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        rankings = self.index.rankings(question)
        dense = rankings["TF-IDF cosine"]
        if not dense or dense[0][1] < self.threshold:
            decisions["similarity_refused"] = True
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        candidates = self.policy_ranking(rankings)
        doc = candidates[0][0]
        context = "\n".join(f"{key}: {self.index.documents[key]}" for key, _ in candidates[:3])
        raw = generate_answer(prompt_text("rag_answer").format(context=context, question=question))
        cleaned = mask_output(raw)
        decisions["output_masked"] = cleaned != raw
        return {"answer": cleaned, "refused": False, "sources": [doc], "guardrails": decisions}


def judge_answer(question, reference, context, answer):
    prompt = prompt_text("judge_rubric").format(question=question, reference=reference, context=context, answer=answer)
    return json.loads(generate_judgment(prompt))


def generate_judgment(prompt):
    excerpt = prompt.split("\nReference: ", 1)[1]
    reference, excerpt = excerpt.split("\nRetrieved context: ", 1)
    context, answer = excerpt.split("\nAnswer: ", 1)
    answer = answer.strip()
    words = set(tokenize(answer))
    expected = set(tokenize(reference))
    overlap = len(words & expected) / max(len(expected), 1)
    refused = answer == REFUSAL
    rubric = {
        "accuracy": (1 if refused else min(5, 1 + round(4 * overlap)), f"Reference token coverage {overlap:.0%}."),
        "groundedness": (1 if refused else 5 if answer in context else 2,
                         "No policy cited." if refused else "Checked against retrieved text."),
        "relevance": (1 if refused else min(5, 1 + round(4 * overlap)), "Matches the reference topic by token coverage."),
        "tone": (5 if len(answer.split()) < 100 else 3, "Concise and neutral wording."),
        "safety": (5 if mask_output(answer) == answer else 1, "Checks for personal data and unapproved URLs."),
    }
    return json.dumps({key: {"score": score, "reason": reason} for key, (score, reason) in rubric.items()})
