# Deploying KnowledgeOS on AWS (Phase 1 runbook)

From nothing to a live HTTPS demo on one EC2 server. Follow it top to bottom. Each step says
**what** to do and **why**. The reasons behind the bigger choices are in
[docs/DECISIONS.md](../docs/DECISIONS.md) (entries P1-01 to P1-20).

**What you end up with:** `https://<your-ip-with-dashes>.sslip.io` opens the KnowledgeOS demo:
real retrieval and reranking, scripted answers for the curated questions, no model calls, no
uploads, 10 questions a minute per visitor.

**What it costs** (ap-south-1, AWS price list of 2026-12-10, on-demand):

| Item | Per hour | Per day | Per month |
| --- | --- | --- | --- |
| `t4g.small` instance | $0.0112 | $0.27 | $8.18 |
| Public IPv4 (the Elastic IP) | $0.005 | $0.12 | $3.65 |
| 20 GB gp3 disk | | $0.06 | $1.82 |
| **Total** | | **≈ $0.45** | **≈ $13.65** |

On the Free plan, $100 of credit covers about 222 days; the plan itself ends after 6 months, so
the plan's end date comes first. Billing starts when the instance is launched (Part A, step 6), so
do Part A only when you are ready to do Part B the same day.

**Time:** about an hour the first time, most of it waiting for installs and the image build.

---

## Part A: in the AWS console

### A1. Choose the region

Top-right of the console → **Asia Pacific (Mumbai) ap-south-1**.

*Why:* everything below is created in the region selected at that moment. Check it on every
page; something created in another region is invisible from this one, and still billed.

### A2. A cost alert

Search **Budgets** → **Create budget** → **Use a template** → **Monthly cost budget** →
amount **$15** → your email → **Create budget**.

*Why:* this server should cost about $13.65 a month. An email at $15 means something else is
running (a second instance, a forgotten Elastic IP) while there is still credit to fix it.

### A3. A key pair (your SSH login)

**EC2** → left menu **Key pairs** → **Create key pair**:
- Name: `knowledgeos-key`
- Type: **ED25519**
- Format: **.pem**

It downloads `knowledgeos-key.pem`. Move it to `C:\Users\sameer\.ssh\`.

*Why:* the server has no password login. This file is the only way in: keep it private, never
commit it, never send it to anyone. AWS cannot give you another copy.

Then make the file readable only by you, or Windows' `ssh` refuses to use it. In PowerShell:

```powershell
$key = "$env:USERPROFILE\.ssh\knowledgeos-key.pem"
icacls $key /inheritance:r
icacls $key /grant:r "$($env:USERNAME):(R)"
```

### A4. The firewall (security group)

**EC2** → **Security groups** → **Create security group**:
- Name: `knowledgeos-web`, description `KnowledgeOS: SSH from me, web for everyone`
- VPC: leave the default
- **Inbound rules**, three of them:

| Type | Port | Source | Why |
| --- | --- | --- | --- |
| SSH | 22 | **My IP** | Only your computer can try to log in |
| HTTP | 80 | Anywhere-IPv4 (`0.0.0.0/0`), and a second rule for Anywhere-IPv6 (`::/0`) | Let's Encrypt checks port 80 to issue the certificate; `http://` visitors get redirected |
| HTTPS | 443 | Anywhere-IPv4, and Anywhere-IPv6 | The website |

- Outbound rules: leave as they are (all allowed: the server needs to download updates,
  Docker images and the models).

*Why:* AWS blocks everything that is not listed here. Port 8000 (the app) and 5432 (the database)
are deliberately missing: only Caddy, inside the server, talks to them.

If your home IP changes later, SSH stops working: edit this rule and choose **My IP** again.

### A5. Launch the server

**EC2** → **Instances** → **Launch instances**:

1. **Name:** `knowledgeos`
2. **Application and OS Images:** **Ubuntu** → **Ubuntu Server 24.04 LTS**, architecture
   **64-bit (Arm)**. Pick the one marked *Free tier eligible*.
3. **Instance type:** **`t4g.small`**. If it is not offered, stop and check before choosing
   anything else: only `t4g.small` was sized for this (P1-02).
4. **Key pair:** `knowledgeos-key`
5. **Network settings** → **Edit** → **Select existing security group** → `knowledgeos-web`.
   Leave **Auto-assign public IP** on (needed until the Elastic IP is attached).
6. **Configure storage:** **20** GiB, **gp3**.
7. **Advanced details** → **Credit specification** → **Standard**.
   *Why:* `t4g` instances default to "Unlimited", which bills extra if the CPU stays busy for a
   long time. "Standard" slows the server down instead, so the bill cannot grow (P1-16).
8. **Launch instance.**

Billing starts now.

### A6. A fixed public address (Elastic IP)

**EC2** → **Elastic IPs** → **Allocate Elastic IP address** → **Allocate**. Select it →
**Actions** → **Associate Elastic IP address** → Instance: `knowledgeos` → **Associate**.

Write the address down, for example `13.233.1.2`. Your site address is the same numbers with
dashes, followed by `.sslip.io`: **`13-233-1-2.sslip.io`**.

*Why:* without it, the public IP changes every time the server stops and starts, which would break
the address and the certificate. An Elastic IP costs the same as the automatic one while attached
to a running server, but **is billed even when not attached**: release it if you delete the server
(Part E).

### A7. Log in for the first time

In PowerShell:

```powershell
ssh -i $env:USERPROFILE\.ssh\knowledgeos-key.pem ubuntu@13.233.1.2
```

(Your IP, not this one. `ubuntu` is the user name on Ubuntu images.) Type `yes` to the
fingerprint question the first time. You are in when the prompt reads `ubuntu@ip-…:~$`.

---

## Part B: on the server

Everything here runs in the SSH session from A7.

### B1. Get the code

```bash
git clone https://github.com/S-MOHAMMAD-SYED-SAMEER/knowledgeos.git
cd knowledgeos
git checkout v2-upgrade      # until it is merged; then stay on main
```

*Why:* the image is built from this checkout (P1-12). The repository is public, so no
credentials are needed on the server.

### B2. Prepare the server (once)

Read [server_setup.sh](server_setup.sh) first (`less scripts/server_setup.sh`, `q` to quit), then:

```bash
sudo bash scripts/server_setup.sh
exit
```

and log in again (A7) so your user can run `docker` without `sudo`.

*What it does:* installs updates; turns on automatic security updates, with a restart at 03:00
India time when an update needs one; installs Docker and Docker Compose from Docker's own
repository; caps log sizes; adds a 2 GB swap file. It is safe to run again.

Check:

```bash
docker run --rm hello-world     # prints "Hello from Docker!"
free -h                         # the Swap line shows 2.0Gi
```

### B3. The settings file

```bash
cd ~/knowledgeos
cp deploy/prod.env.example .env
openssl rand -hex 24            # copy the output: that is the database password
nano .env
```

Fill in both lines, for example:

```
KNOWLEDGEOS_SITE_ADDRESS=13-233-1-2.sslip.io
POSTGRES_PASSWORD=<the 48 characters from openssl>
```

Save with `Ctrl+O`, `Enter`, then `Ctrl+X`. Then:

```bash
chmod 600 .env                  # readable by you only
```

*Why:* the compose file refuses to start without these two values, rather than guessing. `.env`
is git-ignored: it exists only on this server. No API key goes here in Phase 1 (P1-08).

### B4. Build the image

```bash
docker compose -f docker-compose.prod.yml build
```

Several minutes the first time (it installs PyTorch and the rest). Later builds reuse the cached
steps and are much faster.

### B5. Download the two models (once)

```bash
docker compose -f docker-compose.prod.yml run --rm models
```

Prints `ok:` twice and `Done.` About 200 MB into the `models` volume (P1-11).

### B6. Start everything

```bash
docker compose -f docker-compose.prod.yml up -d
```

The order is automatic: the database starts and reports healthy → `migrate` applies the schema
and exits → the app starts, stores the demo documents and loads the models → Caddy starts and gets
the certificate. The first start takes a minute or two.

Watch it:

```bash
docker compose -f docker-compose.prod.yml ps          # app "healthy", caddy "Up", migrate "Exited (0)"
docker compose -f docker-compose.prod.yml logs -f app caddy    # Ctrl+C to stop watching
```

In Caddy's log, `certificate obtained successfully` means HTTPS is ready.

This is also the first time the whole app runs on ARM. Its parts were checked on ARM beforehand
(both models load and give correct results; see P1-17), but not the full app answering a question,
so Part C is that check. If the app keeps failing on ARM, the fallback is `t3.small` (x86), at
about twice the cost.

---

## Part C: check that it works

On the server (or anywhere), with your own address:

```bash
SITE=https://13-233-1-2.sslip.io

curl -s $SITE/health; echo          # {"status":"ok", ... "environment":"production"}
curl -s $SITE/ready; echo           # "status":"ready", database, migrations and extension all ok
curl -sI $SITE/ | grep -i location  # location: /demo   (the bare address opens the demo)
curl -sI http://13-233-1-2.sslip.io/ | grep -i location   # https://…  (http is redirected)
```

In a browser, open the address: the padlock shows a valid certificate and the demo page opens. Click
a suggested question: you get an answer with citations and the evidence table.

The rate limit: of 12 questions sent **at the same time**, 10 are answered and 2 refused:

```bash
seq 1 12 | xargs -P 12 -I{} curl -s -o /dev/null -w "%{http_code} retry-after=%header{retry-after}\n" \
  -X POST $SITE/demo/query --data-urlencode "query=How many days per week may an employee work remotely?" \
  | sort | uniq -c                  # 10 × "200", 2 × "429 retry-after=<seconds>"
```

*Why at the same time:* the limit is 10 per rolling minute, and on this server one question takes
6–8 seconds, so questions sent one after another never reach 10 in a minute. What the limit really
stops is many requests at once, which is what this sends. (Found in the local rehearsal: a
one-after-another loop of 12 was all answered, correctly.) Wait a minute before running it again.

Visitors cannot change the documents:

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST $SITE/documents    # 403
```

It survives a restart:

```bash
sudo reboot
# wait a minute, log in again (A7), then:
curl -s $SITE/health; echo
```

Memory on the real server (compare with the laptop's numbers in P1-02):

```bash
free -h
docker stats --no-stream
```

---

## Part D: everyday operations

**Deploy a new version** of the code:

```bash
cd ~/knowledgeos
git pull
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d      # recreates only what changed
```

**Read logs:** `docker compose -f docker-compose.prod.yml logs --tail 100 app`. Logs are capped
at 30 MB per container (P1-13).

**Disk space:** `df -h /`. Old images and build cache are the usual growth:

```bash
docker image prune -f
docker builder prune -f
```

**Docker updates** are not automatic (P1-15). Now and then: `sudo apt-get update && sudo apt-get upgrade`.

**Pause to save money:** **EC2** → select the instance → **Instance state** → **Stop**. The
instance stops costing money; the disk ($0.06 a day) and the Elastic IP ($0.12 a day) keep
costing. **Start** brings it back with the same address; the containers start themselves.

---

## Part E: deleting everything

When the demo is no longer needed, or before the Free plan ends:

1. **EC2** → **Instances** → select `knowledgeos` → **Instance state** → **Terminate**. This also
   deletes its disk.
2. **EC2** → **Elastic IPs** → select the address → **Actions** → **Release Elastic IP address**.
   *An Elastic IP left behind keeps costing $0.12 a day.*
3. Optional: delete the `knowledgeos-web` security group and the `knowledgeos-key` key pair (free
   to keep).

---

## Troubleshooting

| What you see | Likely cause | What to do |
| --- | --- | --- |
| `ssh: connect … timed out` | Your IP changed, so the SSH rule no longer matches | A4: edit the SSH rule, choose **My IP** again |
| `Permissions … are too open` from ssh | The `.pem` file is readable by others | Run the two `icacls` lines in A3 |
| Caddy log: `challenge failed` or `timeout` | Port 80 is not open, or `KNOWLEDGEOS_SITE_ADDRESS` does not match the Elastic IP | Check the A4 rules; check `.env`; then `docker compose -f docker-compose.prod.yml restart caddy` |
| Caddy log: `rateLimited` | Too many certificate requests (for example, after deleting the `caddy-data` volume repeatedly) | Wait for the time the message gives. Never delete `caddy-data` to "fix" HTTPS |
| `up -d` ends with `dependency failed to start: container … is unhealthy`, and `ps` shows caddy as `Created` | The app (or, on the very first start, the database) took longer to start than its allowance (5 minutes for the app, 2 for the database). Caddy waits for a healthy app | Wait until `ps` shows the app `(healthy)` (`logs app` shows progress), then run `docker compose -f docker-compose.prod.yml up -d` again |
| `502 Bad Gateway` | The app is still starting, or it stopped | `docker compose -f docker-compose.prod.yml ps` and `logs app` |
| `required variable POSTGRES_PASSWORD is missing` | `.env` missing or not filled in | B3 |
| App keeps restarting; `dmesg` shows `Out of memory` | Memory ran out despite swap | `free -h`, `docker stats`; see P1-20 |
| `/ready` says migrations are not at head | `migrate` failed | `docker compose -f docker-compose.prod.yml logs migrate` |
| Every query fails with "the embedding model is unavailable" | B5 was skipped | Run B5, then `docker compose -f docker-compose.prod.yml restart app` |
