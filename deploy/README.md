# Running Amadeus on an AWS server

This moves her from your PC to a small rented computer that is always on. It takes about 30 minutes.
You do steps 1-3 in the AWS website, and the rest by typing commands.

**What it costs:** an EC2 `t4g.small` is roughly $21 a month all-in (server about $16, public
IP address $3.65, 20 GB disk about $2). A new AWS account's free credits cover the first months.
Check current prices in the [AWS pricing calculator](https://calculator.aws/).

**Only one copy may run at a time.** Two copies with the same Telegram token fight over the messages and
paper-trade everything twice. Step 6 tells you when to stop the one on your PC.

---

## 1. Set a budget alarm (2 minutes, do this first)

In the AWS console search for **Budgets** → *Create budget* → *Use a template* → **Monthly cost budget**.
Set it to **$5** and enter your email. You get a mail if the bill is on course to pass it, so nothing can
surprise you.

## 2. Check the region

Top right of the console, next to your name, is the region the server will be created in.

- **A project from the new AWS sign-up (Google or GitHub login)** has one fixed region, shown in
  AWS Settings → your project → Additional info. Everything must be created there; other regions are refused.
  This project's region is **Asia Pacific (Sydney)**.
- **A classic AWS account** can pick any region: choose one outside the United States, such as Tokyo.

The region matters because Binance and Bybit refuse connections from servers in the United States, and
she depends on both. Step 5 tests this from the server before anything is installed.

## 3. Create the server

Search for **EC2** → **Launch instance**, and set:

| Setting | Choose |
|---|---|
| Name | `amadeus` |
| Operating system | **Ubuntu** - "Ubuntu Server 26.04 LTS" (24.04 LTS also works) |
| Architecture | **64-bit (Arm)** |
| Instance type | **t4g.small** |
| Key pair | *Create new key pair* → name `amadeus-key`, type ED25519, format `.pem`. The file downloads once: keep it, it is the key to the server |
| Network | *Allow SSH traffic from* → **My IP**. Leave the HTTP and HTTPS boxes unticked |
| Storage | **20** GiB, gp3 |
| Advanced details → Credit specification | **Standard** (stops any extra charge if the processor is busy for long) |

Press **Launch instance**. After a minute, open the instance and copy its **Public IPv4 address**.

(The exact labels in the console change now and then. If one is missing, the setting is still there
under a similar name.)

## 4. Connect to it

On your PC open **PowerShell** and run (put your server's address in place of `1.2.3.4`):

```powershell
ssh -i $HOME\Downloads\amadeus-key.pem ubuntu@1.2.3.4
```

Answer `yes` to the first question. The prompt changes to `ubuntu@ip-...`: you are now typing on the server.

## 5. Download her and check the connections

On the server:

```bash
git clone https://github.com/chngyi/amadeus-btc-bot.git
cd amadeus-btc-bot
python3 deploy/check_server.py
```

It lists every data source she reads and whether this server can reach it.

- **"All good"** or **"Usable"**: carry on.
- **"NOT READY"**: an exchange she can't work without refuses this server. Stop here; the server would
  need to be in another region.

Then install everything (a few minutes; it also trains her model on the server):

```bash
bash deploy/setup.sh
```

## 6. Move her memory across

**First stop the bot on your PC:** in its window press Ctrl+C and answer **Y**.

Then, in a **second PowerShell window on your PC** (not the server one), copy her settings and history:

```powershell
cd "C:\Users\ch\Desktop\Bot Trading\btc_signal_bot"
scp -i $HOME\Downloads\amadeus-key.pem .env paper_log.db ubuntu@1.2.3.4:amadeus-btc-bot/
```

- `.env` holds her Telegram token and your Claude key. It goes straight from your PC to the server;
  never put it on GitHub or in a chat.
- `paper_log.db` holds the wallets, trades and logs. Skip it and she starts fresh.

## 7. Start her

Back in the server window:

```bash
sudo systemctl start amadeus
journalctl -u amadeus -f
```

The second command shows her log as it happens (Ctrl+C stops watching, not the bot). Within a few seconds
Telegram should say "Amadeus is online", and `/status` should name the server instead of your PC.

From now on she starts by herself when the server boots and restarts 10 seconds after any crash. You can
close PowerShell and switch your PC off.

---

## Day to day

Connect as in step 4, `cd amadeus-btc-bot`, then:

| To | Run |
|---|---|
| see her log | `journalctl -u amadeus -f` |
| see the last 100 lines | `journalctl -u amadeus -n 100 --no-pager` |
| restart her | `sudo systemctl restart amadeus` |
| stop her | `sudo systemctl stop amadeus` |
| get new code from GitHub and restart | `bash deploy/update.sh` |
| re-check the connections, live feeds included | `.venv/bin/python deploy/check_server.py` |

To bring her history back to the PC one day, stop her and copy `paper_log.db` the other way with `scp`.

## Replacing the Claude API key

The key has an expiry date (see the **Expires** column on the API keys page of the Claude Console). When it runs out she keeps forecasting, paper-trading and pinging, but she answers with keyword replies instead of a conversation and rates headlines by keywords; `/status` shows the failure. To replace it:

1. Create a new key in the Claude Console and copy it.
2. On the PC, open `.env` in the project folder and replace the value after `ANTHROPIC_API_KEY=`. Save.
3. Send that one line to the server. In PowerShell, from the project folder (`<address>` is the server's address):

   ```powershell
   Get-Content .env | Where-Object { $_ -like 'ANTHROPIC_API_KEY=*' } | ssh -i $HOME\.ssh\amadeus-key ubuntu@<address> "python3 amadeus-btc-bot/deploy/set_env.py"
   ```

   It answers with the setting's name, its length and its last four characters (compare those with the Console), never the key itself. Nothing else in the server's `.env` is touched.
4. Restart her: `ssh -i $HOME\.ssh\amadeus-key ubuntu@<address> "sudo systemctl restart amadeus"`, then send her any question and check `/status`.
5. Delete the old key in the Console once the new one works.

## Publishing the dashboard (optional)

The dashboard in `dash/` can be a public website without opening the server to the internet:

```
visitor --HTTPS--> CloudFront address --reads--> private S3 bucket <--uploads-- the bot (every minute)
```

1. **A private S3 bucket** in the server's region, with "Block all public access" left on.
2. **A CloudFront distribution** with that bucket as its origin, using an origin access control (OAC), default root object
   `index.html`, "Redirect HTTP to HTTPS", the managed `CachingOptimized` cache policy and the managed `SecurityHeadersPolicy`.
   The bucket policy lets only that one distribution read (`s3:GetObject`, with a condition on the distribution's ARN).
3. **A role for the server** (an instance profile) that may do one thing: `s3:PutObject` on `index.html` and `data.json` in that
   bucket. The bot uses it automatically, so no AWS key is stored anywhere.
4. In `.env` on the server add `DASH_BUCKET=<bucket name>` (and `DASH_REGION=` if it isn't `ap-southeast-2`), then
   `sudo systemctl restart amadeus`.

She uploads the data file every minute with a 20-second cache time and the page whenever it changes. The cost is a few cents a
month: about 44,000 uploads at S3's request price, with CloudFront's free allowance covering the visitors. `/status` shows
"Dashboard snapshot" failing if an upload does not go through.

## If something goes wrong

- **`ssh` says "Connection timed out".** Your home internet address changed. In the EC2 console open the
  instance → *Security* → the security group → *Edit inbound rules* → set the SSH rule's source to **My IP** again.
- **`ssh` complains the key file is "too open".** Move `amadeus-key.pem` into your own user folder
  (for example `C:\Users\<you>\.ssh\`) and use that path.
- **The log says "Conflict: terminated by other getUpdates request".** Two copies are running. Stop the one on the PC.
- **She doesn't answer.** `systemctl status amadeus` shows whether she is running and the last error.
- **A source shows as not answering in `/market`.** Run the connection check; an exchange may have started
  refusing the server.

## Stopping the costs

- **Stop** the instance (EC2 console → *Instance state* → *Stop*): the server charge pauses, the disk
  (about $2 a month) continues, and the public address changes when you start it again.
- **Terminate** deletes the server and its disk for good. Copy `paper_log.db` back first.
- AWS's free plan for new accounts ends after six months or when the credits run out, and the account is
  then closed unless you switch to a paid plan. Put the date in your calendar.
