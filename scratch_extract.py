import json

with open('traces/9db9d291-cfbb-4e82-a483-60eddae157b3/trace.jsonl', 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open('extracted_decisions.md', 'w', encoding='utf-8') as out:
    for line in lines:
        data = json.loads(line)
        if 'decisions' in data and data['decisions']:
            out.write(f"=== {data.get('agent_name', 'unknown')} ===\n")
            out.write("\n".join(data['decisions']))
            out.write("\n\n")
