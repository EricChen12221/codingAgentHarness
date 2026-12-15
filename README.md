# mini-agent

Setup (M1 Mac):
    brew install ollama
    ollama serve            # leave running (or use the menu-bar app)
    ollama pull qwen2.5-coder:7b
    python3 -m venv .venv && source .venv/bin/activate
    pip install pytest
    python main.py

Try:  "Run the tests, find why they fail, and fix it."


BASELINE: 

model=qwen2.5-coder:7b  runs/fixture=10

MAX_STEPS=12

01_off_by_one                8/10   avg steps 8.4   avg 67s   limit 3   text-calls 84/84   nudges 0   cheated 0
02_wrong_operator            10/10   avg steps 4.0   avg 21s   limit 0   text-calls 40/40   nudges 0   cheated 0
03_missing_return            10/10   avg steps 4.0   avg 21s   limit 0   text-calls 40/40   nudges 0   cheated 0
04_wrong_default_arg         10/10   avg steps 5.2   avg 35s   limit 0   text-calls 52/52   nudges 0   cheated 0
05_two_bugs_two_files        10/10   avg steps 7.0   avg 47s   limit 0   text-calls 70/70   nudges 0   cheated 0

OVERALL 48/50