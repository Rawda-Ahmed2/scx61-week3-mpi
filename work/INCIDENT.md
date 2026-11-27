# Incident report: the training job stalls at round 5

A federated-averaging job on a 3-container MPI cluster stops after round 4. No error, no crashed process, all containers healthy. This is the evidence trail, the root cause, the fix, and the proof that the fix is correct.

## Short version

- **Symptom:** rounds 1-4 print, then the job sits silent until the 60 s timeout kills it (`exit=124`).
- **Root cause:** `fedavg_sampling.py` line 40 builds a per-rank list of rounds, `my_rounds`. A client that is not selected for a round never enters that round's loop body, so it never calls `Bcast` or `Reduce`. The collectives run over all 6 ranks, so the other ranks wait forever.
- **Fix:** every rank loops over all 10 rounds. An unselected client still receives the model, skips local training, and contributes `[0, 0]` to the Reduce, which changes neither sum.
- **Proof:** `verify_fix.sh` finishes all 10 rounds, matches the masked oracle and the full oracle, and ends with `VERIFY: ALL CHECKS PASSED`.

## The job

`mpirun --hostfile hostfile -n 6 python3 fedavg_sampling.py --schedule sampling_schedule.json`, run by `run_incident.sh` with a 60 second limit. Rank 0 is the server, ranks 1-5 are clients. `sampling_schedule.json` selects every client in rounds 1-4 and drops client 3 from round 5 onward.

## Symptom, exactly

From `lab/work` on the host:

```bash
bash run_incident.sh
```

Output ends like this (tagged log, last lines):

```
rank 0 round 5: entering Reduce
rank 1 round 5: entering Reduce
rank 2 round 6: entering Bcast
rank 3 round 4: done
rank 4 round 6: entering Bcast
rank 5 round 6: entering Bcast
```

`exit=124`. The last summary line rank 0 printed is `round 4: selected=[1, 2, 3, 4, 5] test acc=0.689 loss=0.8050`. Nothing is printed after that.

## Evidence trail

### 1. Are the containers alive?

```bash
cd lab/config
docker compose ps
```

```
NAME    IMAGE               COMMAND                  SERVICE   CREATED          STATUS                    PORTS
node0   scx61-week1-node0   "/usr/local/bin/entr…"   node0     About an hour ago   Up About an hour (healthy)   0.0.0.0:2222->22/tcp
node1   scx61-week1-node1   "/usr/local/bin/entr…"   node1     About an hour ago   Up About an hour (healthy)   22/tcp
node2   scx61-week1-node2   "/usr/local/bin/entr…"   node2     About an hour ago   Up About an hour (healthy)   22/tcp
```

All three are up and healthy. But the healthcheck only probes sshd inside the container, so this says the containers are fine, not that the program is fine.

### 2. Is the network between the containers fine?

```bash
docker compose exec -u student node0 ssh node1 hostname
docker compose exec -u student node0 ssh node2 hostname
docker compose exec node0 getent hosts node1 node2
```

```
node1
node2
172.18.0.3      node1
172.18.0.4      node2
```

SSH by name works and the names resolve to the right addresses. The network is not the problem.

### 3. Are the rank processes alive, and what are they doing?

```bash
docker compose exec node0 ps -eo pid,pcpu,stat,args | grep fedavg_sampling
docker compose exec node1 ps -eo pid,pcpu,stat,args | grep fedavg_sampling
docker compose exec node2 ps -eo pid,pcpu,stat,args | grep fedavg_sampling
```

```
 3523 96.2 Rl   python3 /home/student/work/fedavg_sampling.py --schedule ...
 3524 96.9 Rl   python3 /home/student/work/fedavg_sampling.py --schedule ...
 3512 96.9 Rl   python3 /home/student/work/fedavg_sampling.py --schedule ...
 3513 11.2 Sl   python3 /home/student/work/fedavg_sampling.py --schedule ...
 3519 97.1 Rl   python3 /home/student/work/fedavg_sampling.py --schedule ...
```

Six Python ranks are alive, two per node, and the busy ones are in state `R` at about 96-97% CPU. Nothing crashed and nothing is sleeping. Open MPI waits by polling, so a rank that waits burns CPU: high CPU here is evidence of waiting, not of progress.

### 4. Is this last week's cause, a message bigger than the eager limit?

```bash
python3 -c "print((20+1)*8, 'bytes')"
docker compose exec -u student node0 bash -lc 'ompi_info --param btl vader --level 9 | grep btl_vader_eager_limit'
```

```
168 bytes
btl_vader_eager_limit: 4096
```

The model is 21 float64 weights, 168 bytes, 24 times below the 4096-byte eager limit. To be sure, I reran the job with the limit raised to 65536:

```bash
docker compose exec -u student node0 bash -lc "cd ~/work && timeout 30 mpirun --hostfile hostfile -n 6 --tag-output --mca btl_vader_eager_limit 65536 --mca btl_tcp_eager_limit 65536 python3 fedavg_sampling_original.py; echo exit=$?"
```

Same stall, `exit=124`. Last week's explanation does not apply here.

### 5. What is the last line each rank printed?

| Rank | Last line | Meaning |
|---|---|---|
| 0 (server) | `rank 0 round 5: entering Reduce` | waiting inside the round-5 Reduce |
| 1 | `rank 1 round 5: entering Reduce` | waiting inside the round-5 Reduce |
| 2 | `rank 2 round 6: entering Bcast` | already waiting in the next round's Bcast |
| 3 | `rank 3 round 4: done` | left the loop after round 4 |
| 4 | `rank 4 round 6: entering Bcast` | waiting in the next round's Bcast |
| 5 | `rank 5 round 6: entering Bcast` | waiting in the next round's Bcast |

Five ranks are inside a collective and one rank is not in the round at all. That is the shape of a missing participant, not of a slow computation.

### 6. Read the code path that decides whether a rank calls the collective

```bash
grep -n "selected" fedavg_sampling.py
```

```
40:my_rounds = [r for r in range(1, fl.ROUNDS + 1) if rank == 0 or rank in schedule[r]]
42:    selected = schedule[rnd]
45:    comm.Bcast(w, root=0)
55:    comm.Reduce(contrib, total, op=MPI.SUM, root=0)
```

The loop is `for rnd in my_rounds:` (line 41). Line 40 keeps a round only if `rank == 0 or rank in schedule[r]`. In `sampling_schedule.json`, client 3 is not in the schedule for rounds 5-10, so rank 3's list is `[1, 2, 3, 4]` and the loop ends after round 4.

## Root cause

The filter on line 40 was meant to skip the local training of a client that is not selected. It skips the whole loop body instead, and the loop body is where `Bcast` (line 45) and `Reduce` (line 55) are called.

`Bcast` and `Reduce` are collectives over `COMM_WORLD`. Every rank of the communicator must call the same collective, in the same order. When rank 3 stops calling, the other five block inside the collective and wait for a partner that will never arrive. MPI does not time out and does not print an error, because from its side nothing is broken: the calls are simply unmatched.

That is also why the containers stay healthy and the processes stay alive at full CPU: the job is not failing, it is waiting.

## The fix

The smallest change that keeps every rank in every collective:

```python
# before
my_rounds = [r for r in range(1, fl.ROUNDS + 1) if rank == 0 or rank in schedule[r]]
for rnd in my_rounds:
    ...
    if rank == 0:
        contrib = np.zeros(fl.W_LEN + 1)

# after
for rnd in range(1, fl.ROUNDS + 1):
    ...
    if rank == 0 or rank not in selected:
        contrib = np.zeros(fl.W_LEN + 1)
```

What an unselected client does now:

1. calls `Bcast` like everyone else, so it receives the current model;
2. skips `fl.local_train`, so it does no work on data it was not asked to use;
3. sends `np.zeros(fl.W_LEN + 1)` to the `Reduce`, which adds zero to both sums (`sum n_k*w_k` and `sum n_k`).

The weighted average is therefore computed only over the clients that really took part, and no rank is ever missing from a collective.

## Verification

```bash
bash verify_fix.sh; echo exit=$?
```

The script checks three things:

| Check | What it runs | Result |
|---|---|---|
| (a) | the enabled schedule, all 10 rounds | the job finishes, no timeout |
| (b) | `compare_fl.py` vs the masked serial oracle | PASS |
| (c) | every client in every round, vs the full oracle | PASS |

```
VERIFY: ALL CHECKS PASSED
exit=0
```

Check (b) is the one that matters for correctness: it proves the fixed program reproduces exactly the run where client 3 sits out rounds 5-10, not some other average. Check (c) proves the zero contribution does not disturb a round where everyone takes part.

## The same bug, a different schedule

`sampling_schedule_b.json` drops client 3 in round 5 only. With the original program this does not hang at round 5, it hangs at round 10:

- rounds 1-9 print (last: `round 9: selected=[1, 2, 3, 4, 5] test acc=0.815 loss=0.4111`);
- rank 3 finishes 9 iterations and exits;
- rank 0 waits for a 10th Reduce that never comes;
- `exit=124`.

The reason is that collectives are matched by call order, not by round number. Rank 3's fifth call is labelled round 6 on its own screen, but it pairs with rank 0's fifth call, which is round 5. Rank 3 silently joins round 5's average, and every call after that is one round behind. The mistake is made in round 5 and the symptom appears in round 10.

With the fix, the same schedule gives:

- vs `serial_masked_b.npz`: PASS, max|dw| between `2.220e-16` and `8.882e-16`;
- vs `serial.npz` (full participation): FAIL from round 5, `3.047e-02` at round 5 down to `1.110e-02` at round 10.

Both results are correct: the fixed run matches the schedule it was given, and differs from a run with every client.

## Notes from this machine

- The `.sh` scripts need a bash shell with `docker` on the PATH. On Windows, Git Bash works; `cmd` does not know `cp`, `ls` or `~`, and `bash run_incident.sh` from `cmd` fails with a WSL relay error.
- `cleanup_ranks.sh` is the way out of a stalled run: it kills the job processes by exact name on all three nodes.
- A stalled job and a healthy `docker compose ps` are normal together. The healthcheck tests SSH, not the program.
