"""Ask the EEG results assistant questions from the command line.

Usage (from the eeg_llm folder):
    py -3.12 ask.py "What is the XGBoost session-level test accuracy?"
    py -3.12 ask.py --file questions.txt
    py -3.12 ask.py --model qwen2.5:32b "..."

Questions file: one question per line. Blank lines and lines starting with # are skipped.
Prints the answer, every tool call with its input and result status, and any warnings.
"""
import argparse
import json
import sys

import adapter as AD
import agent as A


def show(question: str, result: dict, show_output: bool) -> None:
    print("=" * 72)
    print("QUESTION:", question)
    print("-" * 72)
    print("ANSWER:", result["answer"] or "(empty)")
    print("-" * 72)
    if not result["trace"]:
        print("TOOL CALLS: none")
    else:
        print("TOOL CALLS:")
        for step in result["trace"]:
            status = "ok" if step["ok"] else f"ERROR: {step['error']}"
            print(f"  step {step['step']}: {step['tool']}({json.dumps(step['input'])}) -> {status}")
            if show_output and step["ok"]:
                print("    " + json.dumps(step["output"], indent=2).replace("\n", "\n    "))
    print("-" * 72)
    if result["warnings"]:
        print("WARNINGS:")
        for w in result["warnings"]:
            print("  -", w)
    else:
        print("WARNINGS: none")
    print("STOPPED:", result["stopped_reason"])


def read_questions(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    return [q for q in lines if q and not q.startswith("#")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ask the EEG results assistant.")
    parser.add_argument("question", nargs="?", help="one question, in quotes")
    parser.add_argument("--file", help="text file with one question per line")
    parser.add_argument("--model", default=AD.DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--show-output", action="store_true",
                        help="print the full tool results, not only the call status")
    args = parser.parse_args(argv)

    if not args.question and not args.file:
        parser.error("give a question, or --file with questions")

    model = AD.OllamaModel(model=args.model)
    ok, msg = AD.ollama_ready(model.model, model.host)
    if not ok:
        print("Ollama is not ready:", msg, file=sys.stderr)
        return 1

    questions = read_questions(args.file) if args.file else [args.question]
    for q in questions:
        try:
            result = A.run_agent(q, model)
        except AD.AdapterError as exc:
            print("=" * 72)
            print("QUESTION:", q)
            print("ERROR:", exc, file=sys.stderr)
            continue
        show(q, result, args.show_output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
