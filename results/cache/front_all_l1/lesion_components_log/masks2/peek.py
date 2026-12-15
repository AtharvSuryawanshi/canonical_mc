"""Show what the headless agent has done: python3 ~/masks/peek.py [last N actions, default 15]"""
import json, sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
rows = []
for l in open('/home/go23tan/masks2/agent_stream.jsonl'):
    try: e = json.loads(l)
    except Exception: continue
    if e.get('type') == 'assistant':
        for c in e['message']['content']:
            if c['type'] == 'text': rows.append('TEXT: ' + c['text'][:300].replace('\n', ' '))
            elif c['type'] == 'tool_use': rows.append(f"{c['name']}: " + str(c['input'])[:200].replace('\n', ' '))
    elif e.get('type') == 'result':
        rows.append(f"FINISHED ({e.get('subtype')}): " + str(e.get('result'))[:600])
print('\n'.join(rows[-n:]))
