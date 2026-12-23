from src.common import compact

SYSTEM = """Select tools for the request. Output only a JSON array of calls in this form:
[{"name":"function_name","arguments":{"parameter":"value"}}]
If no listed tool fits, return []. Include every requested call, even repeated calls.
Use only listed names and parameters. Preserve JSON types, nested objects and arrays.
Omit unspecified optional arguments. No reasoning, Markdown or explanation."""


def user_message(row):
    return {
        "role": "user",
        "content": "Tools:\n" + compact(row["tools"]) + "\nRequest:\n" + row["query"],
    }


def prompt(tok, row, demos=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for d in demos:
        messages.extend([user_message(d), {"role": "assistant", "content": compact(d["answers"])}])
    messages.append(user_message(row))
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(tok, row, limit):
    prefix = tok.encode(prompt(tok, row), add_special_tokens=False)
    target = tok.encode(compact(row["answers"]), add_special_tokens=False) + [tok.eos_token_id]
    ids = prefix + target
    if len(ids) > limit:
        raise ValueError(f"{row['id']} требует {len(ids)} токенов, max_length={limit}")
    return ids, [-100] * len(prefix) + target
