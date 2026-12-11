# Decisions

Every choice made in the v2 upgrade, with the reason, what else was considered, and what it costs.
Written so each one can be explained in an interview. The milestone 1–10 decisions of v1 are in
[ENGINEERING.md](ENGINEERING.md); this file starts with v2.

Each entry: **Decision** · **Why** · **Considered instead** · **Trade-off**.

---

## Phase 1: deploying it live on AWS (December 2026)

### P1-01 One EC2 server running Docker Compose

- **Decision:** the whole system (database, app, HTTPS proxy) runs as containers on one small
  EC2 instance, started by `docker-compose.prod.yml`.
- **Why:** it is the same Compose setup that already runs and is tested locally, so there is
  almost nothing new to go wrong. A portfolio demo has a handful of visitors, so one machine is
  enough, and it is the cheapest thing that works on the AWS Free plan.
- **Considered instead:** ECS on Fargate (no server to manage, but each task is billed for its
  own memory and the load balancer it needs costs more than this whole server); EKS/Kubernetes
  (far more to run and explain than one app needs); App Runner and Lightsail (simpler, but
  Lightsail is outside the Free plan's EC2 credits and App Runner cannot run Postgres beside it).
- **Trade-off:** one machine is one point of failure. If it stops, the demo is down until it
  restarts. Acceptable for a demo; not what a production system with users would do.

### P1-02 Instance type `t4g.small` (2 vCPU, 2 GiB, ARM)

- **Decision:** `t4g.small`, chosen from measured memory, not a guess.
- **Measured** on 2026-12-10 with `docker stats` and each container's own peak counter
  (`/sys/fs/cgroup/memory.peak`), running `docker-compose.yml` in demo mode with the real
  embedding model and reranker:

  | | App | Database |
  | --- | --- | --- |
  | After start-up (embedding model loaded) | 416 MiB | 71 MiB |
  | After the first question (reranker loaded too) | 555 MiB | 70 MiB |
  | Normal running, after 10 questions | 560 MiB | 74 MiB |
  | Highest point ever reached | **945 MiB** | **137 MiB** |

- **Why:** the containers peak at about 1.1 GB, so the 1 GiB sizes (`t4g.micro`, `t3.micro`,
  `t8i.micro`) cannot hold them. Of the 2 GiB sizes the Free plan allows, `t4g.small` is the
  cheapest in Mumbai ($0.0112 an hour, on-demand Linux, AWS price list of 2026-12-10). With an
  estimated 0.4 GB for Linux, Docker and Caddy, the worst moment uses about 1.5 GB of 2 GiB; a
  2 GB swap file sits behind that (P1-14).
- **Considered instead** (Mumbai, per hour): `t3.small` $0.0224 and `t8i.small` $0.02688 (same
  memory, twice the price or more); `c7i-flex.large` $0.08479 (4 GiB, comfortable, but the $100
  credit would last about 45 days instead of the 6 months of the plan).
- **Trade-off:** ARM, not x86: every dependency must have an ARM build (checked: P1-17), and the
  laptop cannot run the image natively. Speed: a question took 3.5 s on the 16-core laptop and
  6–8 s limited to 2 cores. Slower, but fine for a demo.

### P1-03 Region `ap-south-1` (Mumbai)

- **Why:** chosen by the owner. It is also the cheapest of the regions checked for this
  instance (N. Virginia charges $0.0168 an hour for `t4g.small`).
- **Trade-off:** slower for visitors in the US or Europe (a few hundred milliseconds per request),
  small next to the time a question takes.

### P1-04 PostgreSQL in a container on the same server, not RDS

- **Why:** the demo's data is a fixed, committed corpus that the app writes again on every start
  (`ensure_demo_corpus_seeded`, idempotent), so there is nothing to back up or restore. A managed
  database would add cost and a network hop for no gain here.
- **Considered instead:** Amazon RDS for PostgreSQL (backups, patching and failover done for you;
  supports pgvector).
- **Trade-off:** no automatic backups. When Phase 2 adds user accounts and query logs, that data
  will need backing up (a nightly `pg_dump` to S3, or a move to RDS), recorded then.

### P1-05 Caddy for HTTPS

- **Decision:** Caddy, a web server, is the only container the internet can reach. It gets a free
  certificate from Let's Encrypt on first start, renews it on its own, redirects `http://` to
  `https://`, and forwards each request to the app.
- **Why:** HTTPS with almost no configuration: `deploy/Caddyfile` is about 20 lines, with no cron
  job for renewals.
- **Considered instead:** nginx + certbot (works, but two tools and a renewal job to look after);
  an Application Load Balancer with a free AWS certificate (ACM certificates only work on AWS
  services such as a load balancer, and a load balancer has a fixed hourly charge that is higher
  than this server's).
- **Trade-off:** certificates live in a Docker volume (`caddy-data`). Deleting that volume means
  asking Let's Encrypt again, which has weekly limits.

### P1-06 The address: `<ip-with-dashes>.sslip.io`

- **Decision:** the public address is the Elastic IP written with dashes under `sslip.io`, for
  example `13-233-1-2.sslip.io`. sslip.io is a free public DNS service that answers any such name
  with the IP inside it (checked: `13-233-1-2.sslip.io` resolves to `13.233.1.2`).
- **Why:** a certificate needs a name, not a bare IP, and this one is free and needs no sign-up.
  The EC2 instance's own public name (`ec2-…amazonaws.com`) is believed to be refused by Let's
  Encrypt's policy; this has not been tested here.
- **Considered instead:** buying a domain (about $10–15 a year, outside AWS); can be switched to
  later by changing one line in `.env`.
- **Trade-off:** depends on a free third-party DNS service, and the name looks less polished.

### P1-07 An Elastic IP

- **Why:** an instance's normal public IP changes when it is stopped and started, which would
  break the sslip.io name and the certificate. An Elastic IP stays the same.
- **Cost:** the same $0.005 an hour as any public IPv4 address. It is also charged when **not**
  attached to a running instance, so it must be released when the server is deleted.

### P1-08 The public site is the keyless demo

- **Decision:** the server runs the integrated demo mode (`KNOWLEDGEOS_DEMO_MODE=true`), and the
  bare address opens `/demo`. No Gemini key is given to any container.
- **Why:** the project's rule that the live site must not spend money on model calls unless a
  logged-in user asks a real question, and there are no logins until Phase 2. Retrieval, embedding,
  reranking and citation validation are all real; only the answer text for the curated questions
  is scripted. Uploads, re-indexing and feedback answer 403, so visitors cannot change what the
  demo serves.
- **Trade-off:** a visitor can only get answers to the curated questions; any other question gets
  an honest "no verified answer". Real answers arrive with logins in Phase 2.

### P1-09 Rate limit on every query route, keyed by the visitor's real address

- **Decision:** the existing in-process limit (10 questions a minute per visitor) now also covers
  `POST /demo/query`, and uvicorn runs with `--proxy-headers --forwarded-allow-ips 10.89.0.10`.
- **Why:** measuring showed `/demo/query`, the route a visitor actually uses, had no limit (13
  questions in about a minute were all answered). Each question uses both CPU cores for seconds,
  so one script could make the demo unusable for everyone. Behind Caddy, every request arrives from
  Caddy's address, so without the proxy setting all visitors would share one limit of 10 a minute.
  Trusting the `X-Forwarded-For` header only from Caddy's fixed address means a visitor who sends a
  fake header is ignored (`tests/test_prod_deploy_assets.py`).
- **Considered instead:** `--forwarded-allow-ips '*'` (also safe today, because only Caddy can
  reach port 8000, but it would quietly become unsafe if that ever changed); rate limiting in Caddy
  (needs a plugin that is not in the standard image).
- **Verified** in the local rehearsal through Caddy: 12 questions sent at once got 10 answers and
  2 refusals (429, `Retry-After`, the demo's own error page). Twelve sent one after another were all
  answered, correctly: at 4–12 s a question, they never made 10 in one minute. On a slow server the
  limit is really a cap on how many questions run at the same time.
- **Trade-off:** the counts are in memory, so they reset when the app restarts, and would not be
  shared across several app processes (P1-10).

### P1-10 One app process

- **Why:** each uvicorn worker loads both models again (about 0.5 GB more each), which a 2 GiB
  server cannot afford, and the rate limiter's counts are per process.
- **Trade-off:** requests that arrive together queue behind each other. Fine at demo traffic.

### P1-11 Models downloaded once into a Docker volume on the server

- **Decision:** `docker compose -f docker-compose.prod.yml run --rm models` runs the project's own
  `scripts/download_models.py` into the `models` volume; the app mounts it read-only, with
  `HF_HUB_OFFLINE=1`.
- **Why:** the app is built never to download a model while running (`local_files_only=True`). The
  local `docker-compose.yml` mounts the laptop's own model cache, which a server does not have.
- **Considered instead:** baking the weights into the image (simpler on the server, but every CI
  build would then download them, which the project's decision D9 forbids, and the image would
  grow by about 200 MB).
- **Trade-off:** one extra command on a new server.

### P1-12 The image is built on the server

- **Why:** fewest moving parts: `git pull` and `docker compose build`, nothing else to sign up for.
- **Considered instead:** building in GitHub Actions and pushing to a registry (GHCR or ECR), then
  only pulling on the server. Faster deploys and no build load on the small server; a good next
  step once deploys happen often.
- **Trade-off:** a build uses the server's CPU and memory for several minutes (swap helps), and
  Docker's build cache uses disk (cleaned with `docker builder prune`, see the runbook).

### P1-13 Log size limits

- **Decision:** every container in `docker-compose.prod.yml` keeps at most three log files of
  10 MB; `scripts/server_setup.sh` sets the same as Docker's default for any other container and
  caps the system journal at 200 MB.
- **Why:** Docker's default log driver keeps every line forever. On a 20 GB disk, a busy or
  misbehaving container could eventually fill it, and a full disk stops the database.

### P1-14 A 2 GB swap file, used only when memory is short

- **Why:** the measured peak leaves about 0.4 GB spare. If a spike went past it, Linux would kill
  a process (usually the app). Swap is disk used as emergency memory, so a spike slows the server
  down instead. `vm.swappiness=10` tells Linux to use it only when memory is really short.
- **Trade-off:** 2 GB of the 20 GB disk.

### P1-15 Automatic security updates, with a night-time restart when needed

- **Decision:** `unattended-upgrades` installs security updates every day (Ubuntu's default
  selection: security updates only). If one needs a restart, usually a new kernel, the server
  restarts itself at 21:30 UTC (03:00 in India).
- **Why:** an internet-facing server that nobody logs into for weeks still gets patched. The
  containers come back by themselves after a restart (`restart: unless-stopped`).
- **Trade-off:** a minute or two of downtime on the occasional night. Docker itself comes from
  Docker's own repository and is not updated automatically (an update would restart every
  container in the middle of the day); update it by hand with `sudo apt-get upgrade`.

### P1-16 CPU credits set to "standard"

- **Why:** `t4g` instances are "burstable": they run at 20% of each core all the time and save
  credits to run faster for short bursts. AWS launches them in "unlimited" mode by default, which
  bills extra when the CPU stays busy past its credits. "Standard" mode slows the server down
  instead, so the cost cannot grow.
- **Trade-off:** under sustained load (far beyond demo traffic) questions get slower rather than
  the bill getting bigger. An estimate, not a measurement: at 6–8 s of both cores per question,
  that is roughly 100 questions an hour without slowing down, more in short bursts.

### P1-17 ARM compatibility is checked, and stays checked in CI

- **What was checked on the laptop** (x86, ARM64 through QEMU emulation, 2026-12-10/11):
  - The image builds for `linux/arm64`. Every dependency installed from a ready-made ARM64
    package, nothing compiled from source (torch `2.15.0+cpu` for `aarch64`, psycopg-binary,
    numpy, scipy, scikit-learn, tokenizers, sentence-transformers). The database and Caddy images
    have ARM64 versions too. **Nothing needed lacked ARM support.**
  - On ARM64: the migrations ran; the real BGE model loaded and embedded a sentence (384
    dimensions); the real cross-encoder scored a relevant passage 9.77 and an irrelevant one −11.38.
  - `scripts/server_setup.sh` ran twice in an ARM64 Ubuntu 24.04 container (Docker from Docker's
    ARM64 repository, settings applied, second run changed nothing).
  - **Not checked:** the whole app answering a question on ARM64. Under emulation its start-up
    (embedding the demo documents) did not finish in over 40 minutes, and one test run stalled
    overnight. That is QEMU translating PyTorch's generated ARM code, not ARM itself, but it means
    the first full ARM run will be on the server (runbook, Part C).
- **Decision:** CI's `docker-build` job also runs natively on GitHub's free `ubuntu-24.04-arm`
  runner, and runs `scripts/torch_smoke.py` inside the image there: a model of the same shape as
  the app's (BERT, 384 wide) with random weights, so nothing is downloaded (D9).
- **Why:** the production server is ARM, the laptop and the usual CI runner are x86, and the image
  installs a different PyTorch build on each. Without an ARM build in CI, a dependency without an
  ARM version would first fail on the server, during a deploy.
- **Considered instead:** emulating ARM in CI with QEMU (the laptop showed why not: far too slow
  for model inference).
- **If ARM failed on the server:** `t3.small` (x86, 2 GiB, also on the Free plan) runs the image
  already tested on x86, at $0.0224 an hour: about $0.72 a day in all, so the $100 credit would
  last about 139 days instead of the plan's 6 months.

### P1-18 Ubuntu 24.04 LTS

- **Why:** supported until 2029, unattended-upgrades is built in, and Docker publishes an official
  repository for it that includes the Compose plugin.
- **Considered instead:** Amazon Linux 2023 (AWS's own; its packages include Docker but not the
  Compose v2 plugin, which would have to be installed by hand).

### P1-19 Firewall: SSH from one address only; 80 and 443 for everyone

- **Why:** port 22 open to the whole internet attracts constant password-guessing bots; limiting
  it to the owner's own IP removes them. Port 80 must stay open: Let's Encrypt checks it to issue
  the certificate, and visitors who type `http://` get redirected. Port 8000 is never opened.
- **Trade-off:** if the owner's home IP changes, the SSH rule has to be updated in the console.

### P1-20 No memory limits on the containers

- **Why:** the measured peak fits, and a limit set too tight would kill the app on a startup spike
  that is otherwise harmless. Swap is the safety net instead.
- **Revisit:** after measuring on the real server; if the app's peak on ARM is close to the
  numbers above, a limit of about 1.3 GB on the app would protect the database from it.

### P1-21 The database image is pinned to an exact version: `pgvector/pgvector:1.0.0-pg16`

- **Decision:** every place that starts the database (`docker-compose.yml`, `docker-compose.demo.yml`,
  `docker-compose.prod.yml`, CI's test service, and the setup commands in the docs) uses
  `pgvector/pgvector:1.0.0-pg16`, and a test fails if any of them differs or uses a moving tag.
- **Why:** the old tag, `pg16`, is a moving label. On 2026-12-11 CI got pgvector 1.0.0 from it
  while this laptop's copy of the same tag still had 0.8.7. A server deployed next month could have
  got a different database from the one that was tested. With an exact tag, the laptop, CI and
  the server run the same version, and changing it is a deliberate, reviewed one-line commit.
- **Chosen version:** 1.0.0 on PostgreSQL 16, because it is exactly what CI had just tested: on
  2026-12-11 the `pg16` tag and `1.0.0-pg16` pointed to the same image (digest
  `sha256:e6d8e5e37ceb…`). It has x86 and ARM64 builds.
- **Considered instead:** pinning the digest too (`…:1.0.0-pg16@sha256:…`): fully byte-for-byte
  repeatable, but it would also freeze out the base image's security rebuilds, which the
  maintainers publish under the same version tag. An exact version is the usual balance; the
  digest is recorded above if it is ever needed.
- **Trade-off:** pgvector and PostgreSQL bug-fix releases no longer arrive on their own; upgrading
  means changing the tag (in all places at once; the test enforces that).
