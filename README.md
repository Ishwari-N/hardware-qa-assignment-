# Linux hardware Q&A

## 1. Overview and how to run it

Ask plain-language questions about the Linux machine running the app. Python 3.10 or newer is required. The CLI and both provider adapters use the Python standard library.

From this directory, start Ollama on the same machine and make a tool-capable model available. Then run:

~~~bash
python3 cli.py --model YOUR_OLLAMA_MODEL
~~~

For a first live check, try `ollama pull qwen3:1.7b` followed by
`python3 cli.py --model qwen3:1.7b`. This is the model used for the Colab smoke test.
If Ollama is installed but its server is
stopped, run `ollama serve` in a separate terminal. From the CLI, ask
“How much RAM do I have?” and look for a `checking:` line followed by an
answer that cites a tool. Then enter `/raw free` to compare its byte count
with the answer, and ask “And what about the GPU?” to exercise a follow-up.

For OpenAI, set `OPENAI_API_KEY` in the environment and pass a model that supports Chat Completions function calling:

~~~bash
python3 cli.py --provider openai --model YOUR_OPENAI_MODEL
~~~

Try “How much RAM do I have?”, “Is my SSD NVMe?”, or “Can I add more RAM, and how much?” The CLI keeps the conversation in memory for follow-ups.

| Command | Action |
| --- | --- |
| `/help` | Show CLI commands |
| `/tools` | List the available tool names and what they inspect |
| `/raw <tool>` | Show a local raw excerpt, inspecting the machine on the first request |
| `/raw rotational <device>` | Show the sysfs rotational flag for one device, such as `sda` |
| `/quit` | End the session |

## 2. Architecture

~~~text
User <--> CLI <--> Agent <--> OpenAI or local Ollama
                    |
                    v
            Validated tool session --> Audit log and session cache
                    |
             Fixed argv or path
                    |
                    v
                Pure parser --> Structured result --> Agent
~~~

~~~text
hardware-qa/
  cli.py                   Interactive entry point
  capture_fixtures.py      Save real Linux output locally
  agent.py                 Provider adapters, FakeLLM and tool loop
  tools.py                 Registry, validation, execution, cache and audit
  parsers.py               Pure output parsers
  pytest.ini
  requirements.txt         Test dependency
  tests/
    fixtures/              Synthetic Linux outputs and failure cases
    sample_questions.py    Seven scripted Q&A checks
    test_agent.py
    test_capture.py
    test_parsers.py
    test_providers.py
    test_safety.py
~~~

## 3. Safety model

`ALLOWLIST` fixes executable names, argument lists and kernel paths in code. Startup checks and execution pass the fixed search path `/usr/sbin:/usr/bin:/sbin:/bin` to `shutil.which`. The subprocess receives the same fixed `PATH`. Each command runs through `subprocess.run` with an argument list, `shell=False`, closed stdin, `LC_ALL=C` and a five-second timeout. The runner retains at most 200,000 bytes of combined stdout and stderr. Python reads at most 200,001 bytes per allowlisted `/proc` or `/sys` file to detect truncation and retains at most 200,000 bytes. A truncated excerpt carries a marker. The parser skips truncated output because a cutoff can split a field or number.

The inspection layer reads only. It rejects unknown tools, unexpected parameters and device names outside the ASCII lowercase alphanumeric pattern. Device names can fill one path segment under `/sys/class/block`. The providers make their own HTTP calls outside the inspection layer. The model can request up to six tool rounds per question and at most 11 calls per round. That limit equals the number of allowlisted tools.

The CLI writes `hardware-qa.log` in the current directory. Each entry includes the validated tool name and parameters, exit code when applicable, elapsed time, result status and cache-hit marker. Rejected inputs are redacted. Prompts, API keys and command output stay out of the audit log.

## 4. Accuracy model

Parsers return explicit fields, with missing values represented as null. Quantities carry units in their field names. The prompt tells the model to cite the source tool for each hardware fact, treat tool content as data and use “I don't know from the available data” when evidence is insufficient. The agent enforces that fallback if a question produces no populated tool data. General hardware answers are written by the model and can contain errors.

For recognized RAM upgrade questions and follow-ups, the agent calls `free`, `dmidecode_memory` and `dmidecode_baseboard` and formats the answer directly from their structured results. It uses populated DMI fields for the slot counts and firmware maximum of each system memory array. Missing fields get the “I don't know” fallback, even when `free` reports usable RAM. Headroom requires complete module inventory and a reported maximum for the same array. Actual module compatibility can depend on the CPU, board, firmware and memory configuration.

## 5. Permissions and root handling

Startup reports effective root status and checks for each tool. Both DMI commands require the process to be root. When the executable exists and root is required, the result uses `status="needs_root"` and carries the requested “run with sudo to get this data” hint in the typed result's `error` field. The app never invokes sudo or prompts for a password. With only `free` available, the provider receives the usable RAM figures and the missing permissions, so it can give a partial answer.

## 6. Portability

Linux distributions package the utilities differently. An absent executable returns `unavailable` and identifies the executable whose package to install. Startup checks presence. Individual calls determine whether the flags, kernel interface and permissions work. DMI data can be absent on some platforms and guests. A virtualized system can expose guest-visible topology and hardware. Exact fields vary with utility versions, firmware and architecture. The `lsblk -b -J` invocation reports disk and partition sizes as exact byte counts in `size_bytes`.

## 7. Privacy

Ollama is the default. The adapter connects to `127.0.0.1:11434` without using a proxy. The CLI prints a privacy warning at startup with `--provider openai`. This option sends questions, chat history, tool schemas and structured inspection results to OpenAI. Those results can include hardware models, disk names, mount paths and firmware-reported identifiers such as the product name. Raw excerpts are available locally via `/raw`. Only the OpenAI adapter uses `OPENAI_API_KEY`.

## 8. Tradeoffs and decisions

The cache includes errors and successful results for the life of the CLI session. Restart to refresh dynamic counters or detect changes after installing a utility. The tool layer merges command output and diagnostics into one capped excerpt. For known utility failures it sends the model the status and a short error, while keeping the raw diagnostics local. The root hint uses the shared `error` field to preserve a consistent typed result. The Ollama adapter disables model thinking and allows up to 240 seconds for the HTTP response to accommodate slower local inference. The individual hardware commands retain their five-second timeout.

## 9. What I'd improve with more time

Add anonymized real output fixtures across more Linux distributions and firmware types. Add live provider integration checks and validate individual answer claims against the structured evidence. A cache refresh command would help with dynamic counters.

## 10. What was tested and how to run the tests

~~~bash
python3 -m pip install -r requirements.txt
python3 -m pytest
PYTHONPATH=. python3 tests/sample_questions.py
~~~

For an optional lint check, run `python3 -m pip install ruff==0.17.7` followed by `python3 -m ruff check .` from the repository root.

The seven sample questions use FakeLLM and synthetic fixtures to exercise tool dispatch, follow-up history and expected facts. The pytest suite covers parser edge cases, validation, timeout and output-cap behavior with simulated subprocess calls, read-only refusal, missing results, the round limit, provider payloads with mocked HTTP, and the capture utility.

All 47 tests passed on Windows with Python 3.12.10 and pytest 9.2.0. The earlier 44-test suite also passed in Colab. In a live Colab smoke test, Ollama with `qwen3:1.7b` called `free`, cited it, and returned the same RAM total as `/raw free`. That run used a compatibility wrapper for empty tool arguments. The current agent includes that handling.

The Colab run captured real output from `lscpu`, `free`, `lsblk`, `uname`, `meminfo`, `cpuinfo`, and `product_name`. Colab lacked `lspci` and `dmidecode`, so live GPU and firmware memory checks remain unverified. The checked-in fixtures are synthetic.

To capture real output on the Linux machine, run:

~~~bash
python3 capture_fixtures.py linux-fixtures
# To include a rotational flag, use a device name from /raw lsblk.
python3 capture_fixtures.py linux-fixtures-with-device --device nvme0n1
~~~

The capture command creates a fresh directory, saves successful complete output and prints why it skipped other results. It uses the same allowlist and permission checks as the CLI. Review the raw files for hostnames, device serials and other identifiers before sharing them. On WSL, the CLI and capture reflect the hardware visible to the Linux guest.
