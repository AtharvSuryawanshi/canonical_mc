#!/bin/bash
# Starts the headless lesion-components agent in a detached tmux session `comp_agent` (survives ssh disconnect).
# Run once:  bash ~/masks2/launch.sh      Check:  python3 ~/masks2/peek.py 20 ; cat ~/masks2/agent.log
set -e
if tmux has-session -t comp_agent 2>/dev/null; then echo "comp_agent already running"; exit 1; fi
tmux new -d -s comp_agent "{ hostname; date; } > ~/masks2/agent.log; cd ~/canonical_mc; ~/.claude/remote/ccd-cli/2.1.345-0cb6427fc088 -p \"\$(cat ~/masks2/PROMPT.md)\" --model claude-opus-5-5 --dangerously-skip-permissions --output-format stream-json --verbose < /dev/null > ~/masks2/agent_stream.jsonl 2>> ~/masks2/agent.log; echo exit \$? \$(date) >> ~/masks2/agent.log; exec bash"
sleep 5; tmux ls | grep comp_agent && echo "started; log: ~/masks2/agent.log, stream: ~/masks2/agent_stream.jsonl"
