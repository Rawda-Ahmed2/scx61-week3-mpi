# SCx61 Week 3: Federated Averaging with MPI Collectives

Week 3 lab for SCx61. The job simulates federated learning with MPI: one server and five clients train one model together and exchange only weights. Then a client-sampling change breaks the job, and I debug it from the evidence up.

## The setup

- 3 Docker Compose containers (node0, node1, node2), 2 MPI ranks each, 6 ranks total.
- rank 0 = server, it holds no data. ranks 1-5 = clients with 800, 600, 400, 200, 100 rows.
- model = 21 float64 weights = 168 bytes. 10 rounds. seed 42, so the serial oracle and the MPI run see the same data.
- Open MPI 4.1.4, mpi4py 3.1.4, NumPy 1.24.2, Python 3.11.2.

## Part 1: the three collectives

In `fedavg_v2_collectives.py` I filled three TODOs:

```python
comm.Scatterv([sendbuf, counts, displs, MPI.DOUBLE], shard, root=0)   # 1: give every rank its own rows
comm.Bcast(w, root=0)                                                 # 2: server's model to every rank
comm.Reduce(contrib, total, op=MPI.SUM, root=0)                       # 3: sum [n_k * w_k, n_k]
```

Each client packs `[n_k * w_k, n_k]` (22 numbers) so one Reduce produces both sums that the weighted average needs. Sending `w_k` alone would lose the weighting: the 100-row client would count as much as the 800-row client.

What I got:

- shards: rank 0 = 0 rows, then 800, 600, 400, 200, 100 on ranks 1-5.
- training: round 1 `acc=0.556 loss=1.5403`, round 5 `acc=0.731 loss=0.6709`, round 10 `acc=0.827 loss=0.3834`.
- `python3 compare_fl.py` vs the serial oracle: **PASS**, max|dw| between `2.220e-16` (round 1) and `8.882e-16` (round 4), tolerance `1e-12`.

In `fedavg_v3_allreduce.py` I filled Allreduce and Gather. That version also prints **PASS** vs the oracle, with max|dw| below `1e-15` in every round.

MPI is not bit-identical to the serial run: Reduce adds the contributions in an order the library chooses, and floating-point addition is not associative. The measured difference is ~1e-16, so we compare with a tolerance instead of `==`.

## Part 2: the incident

The team turned on client sampling (`sampling_schedule.json`) in `fedavg_sampling.py`: which clients take part in each round now comes from a schedule file. Client 3 is not selected from round 5 to round 10.

**Symptom:** rounds 1-4 print normally, then nothing. No error, no rank dies. After 60 seconds the timeout stops the job with `exit=124`.

What I checked, with the real output:

| Check | Command | Real output | What it rules out |
|---|---|---|---|
| containers | `docker compose ps` | node0, node1, node2 all `Up About an hour (healthy)` | a dead container. Health only means sshd answers. |
| network | `docker compose exec -u student node0 ssh node1 hostname` (same for node2) | `node1`, `node2` | broken SSH between nodes |
| name lookup | `docker compose exec node0 getent hosts node1 node2` | `172.18.0.3 node1`, `172.18.0.4 node2` | broken Docker DNS |
| processes | `docker compose exec node1 ps -eo pid,pcpu,stat,args \| grep fedavg_sampling` (all 3 nodes) | 6 ranks alive, state `R`, 96.2 / 96.9 / 96.9 / 97.1 % CPU | a crashed or sleeping rank. Open MPI waits by polling, so high CPU means waiting, not progress. |
| message size | `python3 -c "print((20+1)*8, 'bytes')"` and `ompi_info --param btl vader --level 9 \| grep btl_vader_eager_limit` | `168 bytes`, eager limit `4096` | last week's cause. 168 is 24x below the limit. |
| last week's cause, rerun | `mpirun ... --mca btl_vader_eager_limit 65536 --mca btl_tcp_eager_limit 65536` | same stall, `exit=124` | even a 65536 limit changes nothing |
| last line per rank | the tagged log | rank 3 last line `round 4: done`; rank 0 and rank 1 at `round 5: entering Reduce`; ranks 2, 4, 5 at `round 6: entering Bcast` | one rank is missing from the collectives |
| the code | `grep -n selected fedavg_sampling.py`, then read lines 36-63 | line 40 `my_rounds = [r for r in range(1, fl.ROUNDS + 1) if rank == 0 or rank in schedule[r]]`, loop `for rnd in my_rounds:` | the bug |

## Root cause

Line 40 builds a per-rank list of rounds. Rank 3 is not in `sampling_schedule.json` for rounds 5-10, so it runs 4 iterations and leaves the loop.

`Bcast` and `Reduce` are collectives over `COMM_WORLD`. Every rank has to call them, in the same order. Five ranks calling without the sixth wait forever, and MPI prints nothing. The bug is in round 5; the symptom is a silent stall.

## The fix

Before:

```python
# the rounds this rank takes part in (rank 0: all of them)
my_rounds = [r for r in range(1, fl.ROUNDS + 1) if rank == 0 or rank in schedule[r]]
for rnd in my_rounds:
    ...
    if rank == 0:
        contrib = np.zeros(fl.W_LEN + 1)
```

After:

```python
for rnd in range(1, fl.ROUNDS + 1):
    ...
    if rank == 0 or rank not in selected:
        contrib = np.zeros(fl.W_LEN + 1)
```

Every rank now loops over all 10 rounds. A client that is not selected still receives the model with `Bcast`, skips the local training, and sends `[0, 0]` to the `Reduce`. Zeros change neither sum, so the weighted average is still computed only over the clients that really took part, and nobody waits.

## Verification

`bash verify_fix.sh` runs the fixed program three ways:

- (a) the enabled schedule: the job finishes all 10 rounds.
- (b) vs the masked serial oracle: **PASS**.
- (c) every client in every round, vs the full oracle: **PASS**.

It ends with `VERIFY: ALL CHECKS PASSED` and `exit=0`.

## AI Round 2: three claims, three verdicts

The AI answer in the Break Kit makes three claims. None of them is the correct fix.

| Claim | Verdict | Proving command | Real output |
|---|---|---|---|
| A: the network is broken, restart Docker | REFUTED | `docker compose ps`, `ssh node1 hostname`, `getent hosts node1 node2`, `ps` on each node | containers healthy, names resolve to 172.18.0.3 / 172.18.0.4, 6 ranks alive and spinning |
| B: same as last week, raise the eager limit | REFUTED | `python3 -c "print((20+1)*8,'bytes')"`, `ompi_info ... eager_limit`, rerun with 65536 | `168 bytes` vs limit `4096`; the 65536 rerun stalls the same way, `exit=124` |
| C: let the missing client re-send its previous weights | HIDES THE SYMPTOM | run claim C's version, then `compare_fl.py --mpi mpi_claim_c.npz --serial serial_masked.npz` | the job finishes (`exit=0`) but the numbers are wrong: round 5 `max\|dw\| = 4.010e-02`, growing to `3.646e-01` at round 10, `FAIL: first round beyond tolerance = 5` |

Claim C is the interesting one. It makes the deadlock disappear by letting a client that did not train vote with old weights, so the model is averaged over clients that were not in the round. Finishing is not the same as being correct.

## Bonus challenges

### Challenge 1: a second schedule (`sampling_schedule_b.json`, client 3 missing in round 5 only)

My prediction: it does not stop at round 5. It stops at round 10.

What happened with the original program: rounds 1-9 print (last line `round 9: selected=[1, 2, 3, 4, 5] test acc=0.815 loss=0.4111`), rank 3 finishes its 9 iterations and exits, rank 0 waits for a 10th Reduce that never comes, `exit=124`.

Why: collectives are matched by call order, not by round number. Rank 3's 5th call is labelled round 6 on its own screen, but it pairs with rank 0's 5th call, which is round 5. So rank 3 silently joins round 5's average, and every call after that is shifted by one. The error is made in round 5, the symptom appears in round 10.

With the fixed program on the same schedule:

- vs the masked oracle: **PASS**, max|dw| between `2.220e-16` and `8.882e-16`.
- vs the full oracle: **FAIL** from round 5 (`3.047e-02` at round 5, `2.176e-02`, `1.594e-02`, `1.236e-02`, `1.182e-02`, `1.110e-02` at round 10).

That pair is the point: the result matches the clients that really took part, and differs from the run where everyone takes part.

### Challenge 2: a rotating schedule (`sampling_schedule_rot3.json`)

The schedule rotates through 3 clients per round: `[1,2,3] -> [2,3,4] -> [3,4,5] -> [1,4,5] -> [1,2,5]` and repeats. Every client is absent in many rounds, so with the zero-weight fix every rank calls both collectives in every round.

The job finishes all 10 rounds with `exit=0`:

| Round | Selected | acc | loss |
|---|---|---|---|
| 1 | 1, 2, 3 | 0.554 | 1.5578 |
| 2 | 2, 3, 4 | 0.602 | 1.2272 |
| 3 | 3, 4, 5 | 0.646 | 0.9613 |
| 4 | 1, 4, 5 | 0.692 | 0.7889 |
| 5 | 1, 2, 5 | 0.731 | 0.6638 |
| 6 | 1, 2, 3 | 0.764 | 0.5698 |
| 7 | 2, 3, 4 | 0.781 | 0.4989 |
| 8 | 3, 4, 5 | 0.799 | 0.4479 |
| 9 | 1, 4, 5 | 0.818 | 0.4075 |
| 10 | 1, 2, 5 | 0.828 | 0.3810 |

`compare_fl.py --mpi mpi_rot3.npz --serial serial_masked_rot3.npz`: **PASS**, max|dw| between `2.220e-16` and `4.441e-16`.

### Challenge 3: the other correct design

Use a sub-communicator per round: `Comm_split` a communicator that contains the server and the selected clients only, with the unselected ranks passing `MPI.UNDEFINED`, and run `Bcast` and `Reduce` on that sub-communicator. Then the absent clients take part in no collective at all and nobody waits. But `Comm_split` is itself a collective on the parent communicator, so every rank still has to call it every round, and it adds setup cost per round. That is why the zero-weight fix is simpler and cheaper.

## What I took away

- `Up (healthy)` only says the container's SSH is up. It says nothing about my program.
- A rank at 97% CPU in MPI is usually waiting, not working. Open MPI polls while it waits.
- Collectives are matched by call order across the whole communicator. One rank that skips a call is a silent deadlock, with no error message.
- A job that finishes can still be wrong. The only proof is the comparison with the oracle, masked and full.

## Repo contents

- `README.md`: this summary.
- `INCIDENT.md`: the full debugging trail, step by step.
- `AI_LOG.md`: the AI prompts and replies, and the verdicts with the evidence.

The lab code lives in the course folder (`fedavg_v2_collectives.py`, `fedavg_v3_allreduce.py`, `fedavg_sampling.py`); the changed lines are quoted above and in `INCIDENT.md`.
