# AI_LOG: prompts, replies, verdicts

هذا الملف فيه المحادثة الحقيقية مع الـ AI. كل برومبت وكل رد لازم يكونوا زي ما حصلوا بالظبط، من غير تعديل ولا تلخيص، ومفيش أي رد مكتوب من عندي.

قاعدة واحدة: كل حكم (verdict) جنبه الأمر اللي شغّلتيه والـ output الحقيقي. الرأي من غير دليل مش بيتحسب.

---

## Round 1: تشخيص الوقفة

### البرومبت (verbatim)

> الصقي هنا البرومبت الحقيقي اللي بعتيه للـ AI زي ما هو، بكل الـ evidence اللي فيه (docker compose ps، آخر 30 سطر من الـ log، ps على كل node، حلقة الـ rounds).

الشكل اللي كان في `debugging.md` (للعلم بس، لو بعتيه زي ما هو الزقيه زي ما هو):

```
I'm running a 6-rank MPI job (Open MPI 4.1.4, mpi4py) on a 3-container Docker Compose cluster
(node0-node2, 2 ranks per node). All containers show Up (healthy). Federated-averaging training
(rank 0 = server, ranks 1-5 = clients) stalls at round [N]. No error is printed and no process
has died.

Evidence:
- docker compose ps output: [paste]
- Tagged per-rank log (last 30 lines): [paste]
- ps on each node: [paste]
- The round loop of the program (about 40 lines): [paste]

Expected: 10 rounds complete. Actual: [describe].

Give me:
1) your top 2-3 hypotheses ranked by likelihood;
2) for each, one command I can run to confirm or rule it out;
3) the exact output that would confirm vs reject each;
4) the smallest possible fix;
5) one command to prove it worked.
Do not tell me to "check my MPI setup".
```

### رد الـ AI (verbatim)

> الصقي هنا الرد كامل زي ما جالك. لو الرد فيه كود، الزقيه في code block.

### قراري أنا

- الفرضية اللي طلعت أقوى في رد الـ AI:
- الفرضية اللي رفضتها، والأمر اللي رفضتها بيه:
- الفرضية اللي قبلتها، والأمر + الـ output اللي أكدتها بيه:
- الإصلاح اللي نفذته:
- الأمر اللي أثبت إنه شغال:

> ملاحظة: الـ AI يقترح، والمهندس يتحقق. أي فرضية من غير أمر وoutput حقيقي تفضل فرضية.

---

## Round 2: التحقق من رد جاهز

الـ AI في `ROUND2.md` إدّى 3 ادعاءات. ولا واحد فيهم هو الإصلاح الصح.

### البرومبت (verbatim)

> الصقي هنا اللي بعتيه في Round 2: الـ evidence اللي قدّمتيه والطلب (مثال: "أي الادعاءات دي صح؟ وإزاي أتحقق من كل واحد؟"). لو مفيش برومبت مكتوب، اكتبي سطر واحد تقولي فيه إن الرد جه جاهز في `ROUND2.md` وإنك تحققت من كل ادعاء بأمر.

### رد الـ AI (verbatim، من `ROUND2.md`)

> **Claim A: the network between the containers is broken.** Docker's internal DNS on `clusternet` is probably not resolving `node1`/`node2` any more, so one rank cannot be reached. Restart the Docker daemon and run the job again.
>
> **Claim B: same as last week.** The message is probably larger than the eager limit, so the send blocks until the receiver posts a matching receive. Raise the limit and run again:
> `mpirun --mca btl_vader_eager_limit 65536 --mca btl_tcp_eager_limit 65536 …`
>
> **Claim C: give the missing client something to send.** When a client is not selected, let it send its *previous* local weights instead of dropping out. Every client then takes part in every round and the job completes. In a copy of the program, replace the loop header and the contribution lines like this:
>
> ```python
> last_local = np.zeros(fl.W_LEN)                 # add before the loop
> for rnd in range(1, fl.ROUNDS + 1):             # every rank runs every round
>     selected = schedule[rnd]
>     ...
>     if rank == 0:
>         contrib = np.zeros(fl.W_LEN + 1)
>     else:
>         if rank in selected:
>             last_local = fl.local_train(w, shard)      # selected: train as usual
>         n = shard.shape[0]
>         contrib = np.append(n * last_local, n)         # not selected: re-send last weights
> ```

### الحكم والـ evidence

| Claim | Verdict | Proving command | Real output |
|---|---|---|---|
| A: the network is broken | `REFUTED` | `docker compose ps`، `docker compose exec -u student node0 ssh node1 hostname` و`ssh node2 hostname`، `docker compose exec node0 getent hosts node1 node2`، `ps` على كل node | الثلاث containers `Up About an hour (healthy)`؛ `node1` و`node2` بيردوا على SSH؛ `172.18.0.3 node1` و`172.18.0.4 node2`؛ 6 ranks عايشين، state `R`، حوالي 96-97% CPU |
| B: same as last week, raise the eager limit | `REFUTED` | `python3 -c "print((20+1)*8, 'bytes')"`، `ompi_info --param btl vader --level 9 \| grep btl_vader_eager_limit`، وإعادة التشغيل بـ `--mca btl_vader_eager_limit 65536 --mca btl_tcp_eager_limit 65536` | الرسالة `168 bytes` والحد `4096` (أصغر 24 مرة)؛ وإعادة التشغيل بـ 65536 وقفت بنفس الشكل: `exit=124` |
| C: let the missing client re-send its previous weights | `HIDES THE SYMPTOM` | تشغيل نسخة claim C، وبعدها `python3 compare_fl.py --mpi mpi_claim_c.npz --serial serial_masked.npz` | الـ job خلص الـ 10 rounds بـ `exit=0`، بس النتيجة غلط: round 5 `max\|dw\| = 4.010e-02`، round 6 `9.915e-02`، round 7 `1.668e-01`، round 8 `2.361e-01`، round 9 `3.027e-01`، round 10 `3.646e-01`، و`FAIL: first round beyond tolerance = 5` |

> لو الأرقام عنشدك مختلفة عن اللي فوق، الزقي الـ output بتاعك زي ما هو. اللي في الجدول ده من تشغيلي الفعلي.

### ليه

- A اترفض لأن كل أدلة الشبكة سليمة: الأسماء بتتحل، والـ SSH شغال، والـ ranks كلها حية. المشكلة إن الـ ranks مستنية، مش إن حد مش قادر يوصل للتاني.
- B اترفض بالحساب وبإعادة التشغيل: الرسالة 168 بايت والحد الافتراضي 4096، وحتى لما رفعنا الحد لـ 65536 الوقفة زي ما هي. يعني الحجم مش السبب.
- C خلّى الـ job يخلص، بس الـ client اللي مش متختار بقى يصوّت بوزن قديم، فالمتوسط اتحسب على clients مش مشاركة في الـ round. الـ compaشre مع الـ masked oracle فشل من round 5 بالظبط: البرنامج خلص، والنتيجة غلط.
