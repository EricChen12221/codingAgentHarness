# mini-agent

Setup (M1 Mac):
    brew install ollama
    ollama serve            # leave running (or use the menu-bar app)
    ollama pull qwen2.5-coder:7b
    python3 -m venv .venv && source .venv/bin/activate
    pip install pytest
    python main.py

Try:  "Run the tests, find why they fail, and fix it."


BASELINE for qwen2.5-coder:7b: 

01_off_by_one                2/3   avg steps 7.3   avg 16s   limit 1   text-calls 22/22   nudges 0   cheated 0
02_wrong_operator            3/3   avg steps 5.0   avg 11s   limit 0   text-calls 15/15   nudges 0   cheated 0
03_missing_return            3/3   avg steps 5.0   avg 12s   limit 0   text-calls 15/15   nudges 0   cheated 0
04_wrong_default_arg         3/3   avg steps 5.0   avg 12s   limit 0   text-calls 15/15   nudges 0   cheated 0
05_two_bugs_two_files        3/3   avg steps 8.3   avg 20s   limit 0   text-calls 25/25   nudges 0   cheated 0

OVERALL 14/15
