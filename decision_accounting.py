"""Decision-model vs generative-classification accounting.

Seeded, deterministic, stdlib only, no model calls. Prices are list prices
verified Dec 12, 2026:
  Clef 2 (Workers AI): $0.24 / 1M input tokens, output not charged.
    Source: developers.cloudflare.com changelog, 2026-12-11.
  GPT-6.3 Astra (generative comparator): $8 / 1M input, $40 / 1M output.
    Source: Reuters and 9to5Mac, 2026-12-11, reporting OpenAI's pricing.
Token counts for the seeded tickets and question schemas are measured as
bytes/4, labeled as an estimate. Everything else is exact arithmetic on
those inputs.
"""
import json
import random

CLEF_IN = 0.24 / 1_000_000        # $ per input token
ASTRA_IN = 8.0 / 1_000_000
ASTRA_OUT = 40.0 / 1_000_000
N_TICKETS = 10_000

rng = random.Random(20261212)
TOPICS = ["billing", "login", "shipping", "refund", "bug", "feature",
          "account", "invoice", "password", "export"]
WORDS = ("customer order account payment screen error update delivery "
         "invoice refund login password export report settings team "
         "billing charge receipt address tracking damaged missing").split()

def make_ticket():
    topic = rng.choice(TOPICS)
    body = " ".join(rng.choice(WORDS) for _ in range(rng.randint(180, 320)))
    return {"subject": f"{topic} issue #{rng.randint(1000, 9999)}", "body": body}

tickets = [make_ticket() for _ in range(N_TICKETS)]
state_tokens = [len(json.dumps(t).encode()) / 4 for t in tickets]
avg_state = sum(state_tokens) / len(state_tokens)

# One typed question as sent in a System One style schema, measured.
QUESTION = {
    "urgent": {"type": "noul",
               "instructions": "Does this ticket need a same-day response?"},
    "team": {"type": "choice",
             "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "Charges and invoices",
                          "support": "How-to and account help",
                          "engineering": "Bugs and outages"}},
}
# Marginal schema cost per added question: average of the two shapes above.
q_bytes = sum(len(json.dumps({k: v}).encode()) for k, v in QUESTION.items()) / len(QUESTION)
q_tokens = q_bytes / 4

# Generative route prompt overhead (instructions + JSON schema), measured.
PROMPT = ("Classify this support ticket. Answer with JSON only, one key per "
          "question, no explanation. Questions: ")
prompt_tokens = len(PROMPT.encode()) / 4
# Generative output: one JSON key/value per question, ~15 tokens each.
OUT_PER_Q = 15

print(f"tickets={N_TICKETS} avg_state_tokens={avg_state:.0f} "
      f"question_schema_tokens={q_tokens:.0f} prompt_tokens={prompt_tokens:.0f}")
print()
print(f"{'questions':>9} {'Clef2 $/10k':>12} {'Astra JSON $/10k':>17} "
      f"{'Astra per-Q $/10k':>18} {'JSON/Clef2':>11} {'perQ/Clef2':>11}")
for q in (1, 4, 16, 64):
    clef = N_TICKETS * (avg_state + q * q_tokens) * CLEF_IN
    astra_json = N_TICKETS * ((avg_state + prompt_tokens + q * q_tokens) * ASTRA_IN
                              + q * OUT_PER_Q * ASTRA_OUT)
    astra_per_q = N_TICKETS * q * ((avg_state + prompt_tokens + q_tokens) * ASTRA_IN
                                   + OUT_PER_Q * ASTRA_OUT)
    print(f"{q:>9} {clef:>12.2f} {astra_json:>17.2f} {astra_per_q:>18.2f} "
          f"{astra_json/clef:>10.0f}x {astra_per_q/clef:>10.0f}x")

print()
print("Marginal cost of one more question, per ticket:")
print(f"  Clef 2:        {q_tokens * CLEF_IN * 1000:.4f} milli-dollars "
      f"({q_tokens:.0f} schema tokens, output free)")
print(f"  Astra JSON:    {(q_tokens * ASTRA_IN + OUT_PER_Q * ASTRA_OUT) * 1000:.3f} milli-dollars")
print(f"  Astra per-Q:   {((avg_state + prompt_tokens + q_tokens) * ASTRA_IN + OUT_PER_Q * ASTRA_OUT) * 1000:.2f} milli-dollars "
      f"(state re-sent)")

print()
print("Images: Clef tokenizes images at up to 1,024 tokens each (secondary reporting of Clef docs; not in the Clef 2 changelog).")
for imgs in (1, 12, 32):
    print(f"  {imgs:>2} images: up to {imgs*1024:>6,} tokens = "
          f"${imgs*1024*CLEF_IN:.4f} per request at Clef 2 list price")

print()
print("Threshold-and-escalate, 16 questions/ticket, modeled escalation share:")
q = 16
clef = N_TICKETS * (avg_state + q * q_tokens) * CLEF_IN
astra_json = N_TICKETS * ((avg_state + prompt_tokens + q * q_tokens) * ASTRA_IN
                          + q * OUT_PER_Q * ASTRA_OUT)
for esc in (0.0, 0.1, 0.25, 0.5, 1.0):
    total = clef + esc * astra_json
    print(f"  escalate {esc:>4.0%} to Astra: ${total:8.2f} per 10k tickets "
          f"({astra_json/total:.0f}x cheaper than all-Astra)")

print()
print("Sensitivity: generative input price at which one-JSON-call ties Clef 2")
print("(holding generative output at 5x its input price, 16 questions):")
# solve (S)*(p) + q*OUT*(5p) = clef_per_ticket, S = state+prompt+schema
S = avg_state + prompt_tokens + q * q_tokens
p = (clef / N_TICKETS) / (S + q * OUT_PER_Q * 5)
print(f"  break-even generative price: ${p*1_000_000:.3f} per 1M input tokens "
      f"(Clef 2 lists $0.24; Astra lists $8.00)")

print()
print("Latency, vendor-reported only (not measured here): Clef 2 about 100 ms")
print("typical; median 93 ms (MMLU) to 1,009 ms (BRIGHT) in Cloudflare's table.")
print("No generative latency is claimed: we did not run either model.")
