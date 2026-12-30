# Check another agent before your LangChain agent calls it

A LangChain agent with one tool that asks other agents for a quote. [`moltrust-langchain`](https://pypi.org/project/moltrust-langchain/) looks up the MolTrust trust score of the agent named in the tool call. Below the minimum, the tool does not run and the model gets an error message instead.

```bash
pip install -r requirements.txt
python agent_check.py
```

It needs Python 3.11 or later. A scripted model makes the tool calls, so you need no model key. The scores come from api.moltrust.ch, without an account:

```
MolTrust BLOCK did=did:moltrust:0000000000000000 (withheld, score=None)
did:moltrust:d34ed796a4dc4698
  success: answer from did:moltrust:d34ed796a4dc4698
did:moltrust:0000000000000000
  error: Blocked by MolTrust: target agent did:moltrust:0000000000000000 failed the trust check (withheld, min_score=60).
```

The first agent is run by MolTrust and has a starting score that MolTrust assigned. The second one is not registered, so its score is withheld.

To use a real model, install its package and set `MODEL`:

```bash
pip install langchain-anthropic
MODEL=anthropic:claude-sonnet-5-6 python agent_check.py
```

## What to know before you use it

- The score belongs to the DID (decentralized identifier) in the tool call. Whether the agent that answers holds the key of that DID is up to your own call.
- A tool call without a DID goes through. Pass `pass_without_did=False` to refuse it.
- Call the agent with `invoke` or `stream`. With `ainvoke` and `astream` the tool call ends in a `NotImplementedError`.
- A score is reused for 60 seconds. Otherwise a tool call with a DID makes one request to api.moltrust.ch, which allows 60 a minute per IP address.
- If that request fails, a score up to five minutes old still decides. Without one, the tool call is refused. Pass `fail_open=True` to let it through.
