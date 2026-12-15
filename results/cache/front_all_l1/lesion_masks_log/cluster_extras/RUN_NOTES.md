

---------------------------------------------------------------------------------------------------------------------
# Execution notes (added by the launching session; these override the brief above where they conflict)

## You run headless and unattended
- You were started with `claude -p` inside tmux session `masks_agent` on amygdala. There is NO user to answer you.
  Never ask questions, never wait for confirmation: decide yourself and write each decision with its reason into the log.
- Do the work yourself; spawning a subagent is optional (the brief asks for one; a subagent is fine but not required).
- **Your process ends when you end your turn.** So do not stop until the whole job is finished (all networks done, or
  12 h used), the summary is final and the scp commands are written. While compute runs, wait in the FOREGROUND with
  blocking Bash calls (e.g. `until <condition>; do sleep 60; done` with a 10-minute tool timeout, repeated), checking
  progress and fixing failures between waits. Do not rely on background-task notifications.
- Make the compute survive you anyway: after the pilot, launch the full run as a self-contained driver in a separate tmux
  session `masks` (bash + python). It must, without you: process the networks in the brief's order (seed 0 of control,
  f19, f63, f10; then f60, f46, f35, f25; then f42; then seeds 1 and 2 of control, f19, f63, f10 while within 12 h of
  the start), skip networks whose *_masks.npz already exists (restartable), regenerate lesion_masks_summary.txt after
  every finished network, and append the scp commands to the log at the end. You then monitor it, restart crashed
  workers and finish the summary.
- Logs: results/cache/front_all_l1/lesion_masks_log/<hostname>_<date>.log with `hostname` on the first line; every Slurm
  job / worker writes its own log in that folder, also starting with its hostname. Put a one-line progress entry in
  the main log at least every 15 minutes. Helper scripts can live in ~/masks/ (outside the repo).
- Do NOT git commit or push. Do not edit cmc/, front_all.py, lesion_fingerprint.py (import from them), presentation/,
  HANDOFF.md, reports/, IDEAS.md, CLAUDE.md. No figures. Do not cancel other users' jobs. Do not touch tmux session
  `fp` (an old finished run) or `masks_agent` (yourself).

## State at launch (checked)
- Repo /home/go23tan/canonical_mc is at f79e120 (already pulled; `git pull` again is harmless). All 210 networks in
  runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed and all 210 results/cache/front_all_l1/l1front/*_fingerprint.npz
  are present. results/scripts/lesion_masks.py does not exist yet.

## Speed (the user wants results fast)
- Batch: sim() takes K of shape (G, N). Optimise the gates for several targets and lam values at once as one batch of
  G gate rows (e.g. 20 tasks x 3 lams = 60 rows) rather than 60 separate loops; evaluate the k = 1..K_max hard clamps
  and the 20 random controls as batched K rows too. Profile the pilot; report seconds per network in the log.
- Parallelise across networks: one process per network / GPU, with a work queue (atomic `mkdir` claims per network, as
  ~/fp_logs/scripts/worker.sh did) so faster workers take more networks.

## Cluster facts (learned today; verify, don't trust blindly)
- amygdala = Slurm login node (112 cores, usually load ~1, 250 GB RAM). Python:
  /opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python (torch + cmc installed). git:
  `bash -lc 'module add git && git ...'` (`module` does not work in a non-login shell). /usr/bin/time does not exist.
  ssh to compute nodes fails; use `srun --jobid=<id> --overlap` to look inside a job.
- GPUs: partition `gpu`, nodes thalamus and hypothalamus, 2x A40 each, `--gres=gpu:1`, QOS max 2 GPUs per user. Other
  users often hold all 4 GPUs for days. Check `sinfo -p gpu -N -O 'NodeList:20,CPUsState:20,GresUsed:30'` and
  `srun --test-only -p gpu --gres=gpu:1 -c 8 --mem 16G -t 12:00:00 true` (prints the expected start). The fingerprint
  job ran `srun -p gpu --gres=gpu:1 -c 8 --mem 16G -t 06:00:00 ...` inside a tmux window; on an A40 one network's
  20-task x ~250-lesion fingerprint took ~20 s (chunk 256) vs ~5 min on 8 CPU threads.
- CPU: `cpu-big` was blocked until Dec 15 this afternoon (check with --test-only). `cpu-parallel` (default): max 5000M
  memory per job, QOS cpu=16 per job; ~25 min queue this afternoon. If Slurm can't start things soon, running directly
  on amygdala with `nice -n 10` is acceptable (the user allowed it for the triad run): leave at least half of its cores
  and memory free.
- Use whatever gets results soonest: GPUs if one starts within minutes, plus CPU workers in parallel.

## At the very end
Write results/cache/front_all_l1/lesion_masks_log/DONE.txt with: hostnames used, pilot numbers (binarisation, the
keep = 1 null check, timing), the lam values and why, the launch config, the networks finished, total wall time, and the
scp commands (PowerShell, from C:\Users\athar\Documents\Github\canonical_mc, host go23tan@172.25.3.237). Print the same
as your final message.
