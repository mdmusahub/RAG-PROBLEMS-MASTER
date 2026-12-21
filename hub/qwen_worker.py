"""Private stdio worker. Reuse the original project generator and cache."""
import json
from pathlib import Path
import sys
import traceback

output, sys.stdout = sys.stdout, sys.stderr
sys.path.insert(0, str(Path.cwd()))
from llm import qwen

for line in sys.stdin:
    try:
        query, context = json.loads(line)
        response = {"answer": qwen.generate(query, context)}
    except Exception:
        traceback.print_exc()
        response = {"error": True}
    print(json.dumps(response), file=output, flush=True)
