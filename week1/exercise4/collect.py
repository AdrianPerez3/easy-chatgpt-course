"""Capture the real local Ollama exchanges for Exercises 3 and 4."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


HOST = "127.0.0.1:11434"
SERVER = f"http://{HOST}"
OPENER = build_opener(ProxyHandler({}))
PROMPTS = (
    ("Direct instruction", "Explain in exactly two bullet points how to keep a laptop battery healthy. Start each bullet with a verb."),
    ("Few-shot rule", "dax becomes XAD-3. spro becomes ORPS-4. Using the same rule, what does brine become? Reply with only the transformed string."),
    ("Format", "Return only a valid JSON object with one key named celsius whose numeric value is the Celsius equivalent of 68 °F. Use no Markdown."),
    ("Language", "En español, explica en una sola frase por qué el cielo se ve azul durante el día."),
    ("Code", "Write a Python function is_even(n) that returns a bool. Output only the function code."),
    ("Verifiable arithmetic", "Calculate 37,421 × 28,963. Reply with only the decimal integer."),
)


def server_version():
    try:
        with OPENER.open(f"{SERVER}/api/version", timeout=1) as response:
            return json.load(response)["version"]
    except URLError:
        return None


def wait_for_server(process, log_path):
    for _ in range(40):
        version = server_version()
        if version:
            return version
        if process.poll() is not None:
            break
        time.sleep(0.25)
    raise RuntimeError(f"Ollama failed to start. See {log_path}.")


def capture(command, env, cwd=None):
    response = subprocess.run(command, env=env, cwd=cwd, text=True, capture_output=True)
    if response.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {response.returncode}\n{response.stderr.strip()}")
    return response.stdout


def save(output, evidence):
    staging = output.with_suffix(".json.tmp")
    staging.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(output)


def run_completions(args, env, output, evidence):
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="w1-local-calls-") as temp:
        directory = Path(temp)
        for name in ("call.py", "call.sh"):
            shutil.copyfile(source / name, directory / name)
        clients = {
            "call.py": [sys.executable, "call.py"],
            "call.sh": ["bash", "call.sh"],
        }
        comparisons = [("baseline", args.primary, 0.7, client) for client in clients]
        comparisons.extend(
            (f"temperature {temperature} run {trial}", args.primary, temperature, "call.sh")
            for temperature in (0.0, 1.5)
            for trial in range(1, 4)
        )
        comparisons.append(("alternate model", args.alternate, 0.7, "call.sh"))
        for label, model, temperature, client in comparisons:
            print(f"Exercise 4 · {label} · {client}", flush=True)
            settings = f"OPENAI_ENDPOINT={SERVER}/v1\nMODEL={model}\nTEMPERATURE={temperature}\n"
            (directory / ".env").write_text(settings, encoding="utf-8")
            stdout = capture(clients[client], env, cwd=directory)
            evidence["exercise4"].append({
                "label": label, "model": model, "temperature": temperature,
                "client": client, "stdout": stdout,
            })
            save(output, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", default="ministral-3:14b")
    parser.add_argument("--alternate", default="qwen3:1.7b")
    parser.add_argument("--output", type=Path, default=Path.home() / "Desktop/Week1-exercises-1-4-evidence.json")
    args = parser.parse_args()

    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:/._-]*", tag) for tag in (args.primary, args.alternate)):
        parser.error("Use valid Ollama model tags for --primary and --alternate.")
    if args.primary == args.alternate:
        parser.error("Use two different model tags.")

    ollama = shutil.which("ollama")
    if not ollama:
        parser.error("Ollama must be installed and on PATH.")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"Evidence already exists at {output}. Use --output to choose a new file.")
    log_path = output.with_suffix(".ollama.log")
    env = {
        name: value for name, value in os.environ.items()
        if not name.startswith("OPENAI_") and name not in {"MODEL", "TEMPERATURE"}
    }
    env.update(
        OLLAMA_HOST=HOST, OPENAI_API_KEY="ollama",
        NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1",
    )
    daemon = None
    try:
        version = server_version()
        if not version:
            print("Starting local Ollama", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                daemon = subprocess.Popen([ollama, "serve"], env=env, stdout=log, stderr=log)
            version = wait_for_server(daemon, log_path)

        print(f"Checking or downloading {args.primary}", flush=True)
        subprocess.run([ollama, "pull", args.primary], env=env, check=True)
        evidence = {
            "machine": {"os": platform.system(), "os_version": platform.mac_ver()[0], "architecture": platform.machine()},
            "ollama_version": version, "primary_model": args.primary, "alternate_model": args.alternate,
            "exercise3": [], "exercise4": [],
        }
        for case, prompt in PROMPTS:
            print(f"Exercise 3 · {case}", flush=True)
            answer = capture([ollama, "run", args.primary, prompt], env)
            evidence["exercise3"].append({"case": case, "prompt": prompt, "stdout": answer})
            save(output, evidence)

        print(f"Checking or downloading {args.alternate}", flush=True)
        subprocess.run([ollama, "pull", args.alternate], env=env, check=True)
        run_completions(args, env, output, evidence)
        print(f"Saved evidence to {output}")
    finally:
        if daemon is not None:
            daemon.terminate()
            try:
                daemon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()


if __name__ == "__main__":
    main()
