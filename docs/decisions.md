# Decision records

## Order-time feature contract

- **Context**. The synthetic table includes actual outcomes and an ambiguous preparation field.
- **Decision**. Treat prep_time_min as the kitchen estimate available at checkout and rider_load as the contemporaneous dispatch snapshot. Exclude outcome and identity columns.
- **Consequence**. A real rollout depends on verifying field provenance and request timestamps against upstream sources.

## Training and serving parity

- **Context**. Encoding IDs, filling missing values and deriving time features in two places can change predictions at serving time.
- **Decision**. Store the training restaurant frequencies and fitted transformers inside each prediction pipeline. Reuse the restaurant lookup from the same release.
- **Consequence**. Changing the feature contract or restaurant reference data requires a new release and offline parity checks.

## Cancellation intervention

- **Context**. Missing a cancellation and calling an order unnecessarily have different costs.
- **Decision**. Choose the minimum-cost decision threshold using out-of-fold scores. Give the higher band a bounded human-review queue.
- **Consequence**. Reviewers confirm uncertain orders before taking action and can override model suggestions.

## Policy response

- **Context**. Sources are short, fictional policy documents and local model weights were unavailable on the default workspace connection.
- **Decision**. Use an extractive stub, cosine Chroma search and an explicit refusal cutoff. Refuse when the policy index is absent.
- **Consequence**. The assistant can omit valid answers when terminology differs and a support agent handles those cases.

## Risk register

| Risk | Indicator | Response |
| --- | --- | --- |
| Delayed feature snapshots | ETA or load values arrive after the scoring timestamp | Block release until the time contract is verified |
| Ongoing over-flagging in one city | City false-positive rate widens over multiple batches | Review calibration, segment support and policy |
| Weak policy retrieval | More gold queries refuse or cite unrelated policies | Review paraphrases and route uncertain questions to support |
| Shared log paths under multiple workers | Log backlog or interleaved records | Run one worker for this exercise and use a central log sink for a scaled release |
| Sensitive identifiers in support replies | Guardrail fixture fails or a privacy review finds a missed pattern | Stop rollout and extend masking fixtures |
