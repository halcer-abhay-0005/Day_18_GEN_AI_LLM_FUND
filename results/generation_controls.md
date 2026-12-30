# Controlled generation — what each setting actually does

Model `qwen3:8b` (Ollama, `think=false` unless stated), 27 calls, local machine. Median latency 4.4 s, median decode 11.2 tokens/s.

Every response below is verbatim. The prompts and seeds are in `scripts/controlled_generation.py`.

## 1. Temperature (seed fixed at 42)

Prompt: _Name three short reasons a startup should use a managed database. Use three bullet points._

| temperature | tokens | latency | mean Jaccard vs cooler runs | output |
|---|---|---|---|---|
| 0.0 | 85 | 12.7 s | 1.00 | - **Reduced operational overhead**: Managed databases handle maintenance, updates, and bac… |
| 0.5 | 75 | 6.6 s | 0.56 | - **Reduced operational overhead**: Managed databases handle maintenance, backups, and upd… |
| 0.9 | 50 | 4.3 s | 0.27 | - **Reduces operational complexity** by offloading database management tasks to experts.  … |
| 1.3 | 53 | 4.6 s | 0.29 | - **Reduces operational complexity** by offloading database management tasks to experts.  … |

Full outputs:

**temperature = 0.0**

```text
- **Reduced operational overhead**: Managed databases handle maintenance, updates, and backups, allowing the team to focus on core business functions.  
- **Scalability and performance**: Cloud providers offer flexible scaling and optimized performance, ensuring the database can grow with the startup’s needs.  
- **Enhanced security and compliance**: Managed services often include built-in security features and compliance certifications, reducing the risk of data breaches.
```

**temperature = 0.5**

```text
- **Reduced operational overhead**: Managed databases handle maintenance, backups, and updates, freeing developers to focus on core product development.  
- **Improved scalability and performance**: Cloud providers optimize database performance and scale resources automatically to meet demand.  
- **Enhanced security and compliance**: Managed services offer built-in security features and compliance certifications, reducing the risk of data breaches.
```

**temperature = 0.9**

```text
- **Reduces operational complexity** by offloading database management tasks to experts.  
- **Improves reliability and security** with built-in features and regular updates.  
- **Scales efficiently** with cloud-native capabilities tailored for growing startups.
```

**temperature = 1.3**

```text
- **Reduces operational complexity** by offloading database management tasks to experts.  
- **Improves reliability and security** with built-in features and regular updates.  
- **Scales efficiently** with pay-as-you-go models that adapt to growing needs.
```

Reading: temperature 0 is the arg-max path, so the three bullets are the model's safest guess. Higher values flatten the distribution and the wording, ordering and sometimes the content change. The task ('three reasons') survives; the specific reasons do not. For a support bot that must be consistent, that is the difference between a product and a slot machine.

## 2. Determinism at temperature 0 (5 identical requests, seed 42)

Byte-identical outputs: **yes**; distinct outputs: 1.

- run 1 (27 tok, 2.7 s): 'LLM inference is expensive because it requires significant computational resources to process and generate each response, especially for large models with many parameters.'
- run 2 (27 tok, 2.4 s): 'LLM inference is expensive because it requires significant computational resources to process and generate each response, especially for large models with many parameters.'
- run 3 (27 tok, 2.6 s): 'LLM inference is expensive because it requires significant computational resources to process and generate each response, especially for large models with many parameters.'
- run 4 (27 tok, 2.5 s): 'LLM inference is expensive because it requires significant computational resources to process and generate each response, especially for large models with many parameters.'
- run 5 (27 tok, 2.5 s): 'LLM inference is expensive because it requires significant computational resources to process and generate each response, especially for large models with many parameters.'

This is *observed* determinism on this machine, not a guarantee. Sampling is only one source of variance: GPU/CPU reduction order, batching, thread count and the server version can all change the logits. Temperature 0 removes the dice, not the hardware. Any product that needs exact repeats must cache the response, not re-ask the model.

## 3. Seed control at temperature 0.9

| seed | sample | tokens | output |
|---|---|---|---|
| 42 | 1 | 27 | 'LLM inference is expensive because it requires significant computational resources to process and generate eac' |
| 42 | 2 | 27 | 'LLM inference is expensive because it requires significant computational resources to process and generate eac' |
| 7 | 1 | 28 | 'LLM inference is expensive because it requires significant computational resources to process and generate eac' |
| 7 | 2 | 28 | 'LLM inference is expensive because it requires significant computational resources to process and generate eac' |

Same seed, same output: **yes**. Different seed, different output: **yes**. The seed fixes the random stream; it does not make a sampled response *correct*, and it is backend-specific (Ollama's seed is not portable to another server).

## 4. Top-p at temperature 0.9

| top_p | distinct outputs (of 2) | mean pairwise Jaccard | tokens |
|---|---|---|---|
| 0.1 | 1 | 1.00 | 85, 85 |
| 0.5 | 1 | 1.00 | 79, 79 |
| 1.0 | 1 | 1.00 | 50, 50 |

First output at each top-p:

**top_p = 0.1**

```text
- **Reduced operational overhead**: Managed databases handle maintenance, updates, and backups, allowing the team to focus on core business functions.  
- **Scalability and performance**: Cloud providers offer flexible scaling and optimized performance, ensuring the database can grow with the startup’s needs.  
- **Enhanced security and compliance**: Managed services often include built-in security features and compliance certifications, reducing the risk of data breaches.
```

**top_p = 0.5**

```text
- **Reduced operational overhead**: Managed databases handle maintenance, updates, and backups, allowing the team to focus on core business functions.  
- **Improved security and compliance**: Providers offer built-in security features and compliance certifications, reducing the risk of data breaches.  
- **Scalability and performance**: Managed services automatically scale resources to meet demand, ensuring consistent performance as the startup grows.
```

**top_p = 1.0**

```text
- **Reduces operational complexity** by offloading database management tasks to experts.  
- **Improves reliability and security** with built-in features and regular updates.  
- **Scales efficiently** with cloud-native capabilities tailored for growing startups.
```

Top-p truncates the candidate set before sampling. At 0.1 only the most probable tokens survive, so temperature has little left to randomise; at 1.0 the long tail is available and the three reasons start to drift. Temperature and top-p are not independent knobs: raising one while lowering the other can leave the output roughly as random as before.

## 5. max_tokens is a hard truncation, not a request

| max_tokens | completion tokens | finish_reason | output |
|---|---|---|---|
| 12 | 12 | `length` | '- **Reduced operational overhead**: Managed databases handle maintenance,' |
| 120 | 85 | `stop` | '- **Reduced operational overhead**: Managed databases handle maintenance, updates, and backups, allowing the team to foc' |

With `max_tokens=12` the answer stops mid-list (`finish_reason='length'`); a caller that ignores `finish_reason` will show a cut-off answer as if it were complete. The parameter caps the completion, it does not ask the model to be brief — a prompt-level instruction does that.

## 6. Stop sequences and thinking mode

| setting | completion tokens | finish_reason | chars |
|---|---|---|---|
| no stop | 133 | `stop` | 755 |
| stop='\n\n' | 69 | `stop` | 363 |

With stop:

```text
Caching helps an API by reducing the load on the server and improving response times. When a request is made to an API, the cached data can be retrieved quickly instead of querying the database or external services. This not only speeds up the response but also reduces the amount of data that needs to be processed, leading to better performance and scalability.
```

The stop sequence ends generation at the first blank line, which is how a two-paragraph request becomes one paragraph. It is a literal string match, so `\n\n` will also fire inside code blocks or markdown tables. Stopping is cheap (fewer tokens) and lossy (the rest is never generated).

### Thinking on vs off (Qwen3)

| mode | completion tokens | latency | thinking chars | output |
|---|---|---|---|---|
| think=false | 120 | 12.2 s | 0 | '**Likely Cause:**  \nThe VPN connection is dropping every hour due to **idle timeout settings** on th' |
| think=true | 200 | 19.7 s | 978 | '' |

Thinking mode spends extra tokens on a reasoning trace before the answer. It is not free: latency grows roughly with the trace, the trace counts against `max_tokens`, and a truncated trace can produce an empty final answer. For a latency-sensitive endpoint it is a deliberate trade, not a free quality upgrade.

## What these experiments do not show

- They do not rank models: one 8B model on one machine.
- They do not prove temperature 0 is reproducible on another backend or after an upgrade.
- They do not measure answer *quality*; that is Task C, with a frozen set and mechanical scorers.

