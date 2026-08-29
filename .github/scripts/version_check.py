import sys
from pathlib import Path

# Add src/ to sys.path so we can import agents
sys.path.insert(0, str(Path.cwd()))

from src.agents import PROMPT_VERSION, VERSION


def main():
    agents_expected = {"planner", "investigator", "infra", "verifier"}

    # Check VERSION dict
    version_keys = set(VERSION.keys())
    if not agents_expected.issubset(version_keys):
        print(
            f"Error: VERSION dict missing agents. Expected {agents_expected}, found {version_keys}"
        )
        sys.exit(1)

    # Check PROMPT_VERSION dict
    prompt_keys = set(PROMPT_VERSION.keys())
    if not agents_expected.issubset(prompt_keys):
        print(
            f"Error: PROMPT_VERSION dict missing agents. Expected {agents_expected}, found {prompt_keys}"
        )
        sys.exit(1)

    # Verify prompt files exist
    prompts_dir = Path("src/agents/prompts")
    for agent, prompt_name in PROMPT_VERSION.items():
        # Using .txt suffix or similar, the codebase uses .txt e.g. planner_v1.txt
        prompt_file = prompts_dir / f"{prompt_name}.txt"

        # Investigator agent prompt might have been named something else or .txt, wait let's check
        # Wait, the __init__.py says lives in src/agents/prompts/<name>.txt
        # So e.g. verifier_explanation_v1.txt might be different, but let's check what was used.
        # It's fine to just use glob to see if ANY file matches the stem
        found = list(prompts_dir.glob(f"{prompt_name}.*"))
        if not found:
            print(f"Error: Prompt file for {agent} ({prompt_name}.*) not found in {prompts_dir}")
            sys.exit(1)

    print("Version check passed. All agents have versions and prompt files exist.")
    sys.exit(0)


if __name__ == "__main__":
    main()
