"""Stakehold Fence Partners - Instantly reply bot.

Instantly "reply_received" webhook -> Slack card (lead reply, sentiment, AI draft, Send / Edit & send / Dismiss)
-> Attio (Stakehold Fencing Partners workspace) sync in the background.
"""
import os
import json
import re
import time
import threading
from datetime import datetime, timezone
import requests
import anthropic
from flask import Flask, request, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# --- Config ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ATTIO_API_KEY = os.getenv("ATTIO_API_KEY")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN")
INSTANTLY_API_KEY = os.getenv("INSTANTLY_API_KEY")
# Optional: if set, incoming webhooks must carry ?secret=<value> (or a "secret" field in the body).
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")

# Any address whose domain contains one of these keywords is one of OUR mailboxes.
OWN_DOMAIN_KEYWORDS = [k.strip().lower() for k in os.getenv("OWN_DOMAIN_KEYWORDS", "stakehold").split(",") if k.strip()]

# Attio workspace members (Stakehold Fencing Partners). Deal owner = whoever's inbox sent the email.
ATTIO_OWNER_GRIFFIN = os.getenv("ATTIO_OWNER_GRIFFIN", "ffce2b18-c9a6-4b1d-9524-4862bd0f995e")
ATTIO_OWNER_JJ = os.getenv("ATTIO_OWNER_JJ", "56ef7b28-6a05-4500-a78d-83a5d97d3b13")
ATTIO_DEAL_STAGE = os.getenv("ATTIO_DEAL_STAGE", "Hot Lead")
ATTIO_SOURCING_CHANNEL = os.getenv("ATTIO_SOURCING_CHANNEL", "Outbound - Instantly Sequence")

# Claude (drafts + own classification) and Slack (cards) are optional. With only INSTANTLY_API_KEY and
# ATTIO_API_KEY set, the bot takes the reply status from Instantly's own lead labels and writes to Attio.
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

# Instantly webhook event -> Attio people.reply_status
EVENT_STATUS = {
    "lead_interested": "Interested",
    "lead_meeting_booked": "Interested",
    "lead_meeting_completed": "Interested",
    "lead_closed": "Interested",
    "lead_not_interested": "Not Interested",
    "lead_out_of_office": "Out of Office",
    "lead_wrong_person": "Wrong Person",
    "lead_unsubscribed": "Unsubscribed",
}

# Replies already sent (prevents Slack retries from sending twice).
_sent_replies = set()

# Attio people.reply_status options this bot writes.
STATUSES = ["Interested", "Not Now", "Not Interested", "Wrong Person", "Out of Office", "Unsubscribed"]
# These never overwrite a status a person already has.
SOFT_STATUSES = {"Out of Office"}
STATUS_EMOJI = {
    "Interested": ":large_green_circle:", "Not Now": ":large_yellow_circle:",
    "Not Interested": ":red_circle:", "Wrong Person": ":white_circle:",
    "Out of Office": ":white_circle:", "Unsubscribed": ":red_circle:",
}

_FREE_MAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com", "me.com", "mac.com",
    "live.com", "msn.com", "comcast.net", "att.net", "sbcglobal.net", "bellsouth.net", "verizon.net",
    "cox.net", "charter.net", "earthlink.net", "protonmail.com", "proton.me", "ymail.com", "rocketmail.com",
    "frontier.com", "windstream.net", "centurylink.net", "embarqmail.com", "mail.com", "gmx.com", "zoho.com",
}

_AUTO_REPLY_RE = re.compile(
    r"(out of (the )?office|away from (the|my) office|on vacation|on holiday|auto(matic)?[- ]?reply|"
    r"i will be back|i'll be back|returning on|will return|limited (access to )?email|currently away|"
    r"thank you for (your email|contacting)[^.]{0,80}(as soon as possible|shortly|within))",
    re.I,
)


# ============================================================
# HELPERS
# ============================================================

def clean_slack_email(email: str) -> str:
    """Undo Slack's auto-linking of emails/domains."""
    if not email:
        return ""
    email = email.replace("[at]", "@")
    email = re.sub(r'<https?://([^|>]+)\|[^>]+>', r'\1', email)
    email = re.sub(r'<https?://([^>]+)>', r'\1', email)
    email = re.sub(r'<mailto:([^|>]+)\|[^>]+>', r'\1', email)
    return email


def _bare_email(s: str) -> str:
    m = re.search(r"[\w.+'-]+@[\w-]+(\.[\w-]+)+", s or "")
    return m.group(0).lower() if m else ""


def _domain(email: str) -> str:
    return email.split("@", 1)[1].lower() if "@" in email else ""


def is_own_address(email: str) -> bool:
    d = _domain(email)
    return bool(d) and any(k in d for k in OWN_DOMAIN_KEYWORDS)


def llm_safe(text: str, limit: int = 12000) -> str:
    """Strip HTML/styles/inline images so a huge email can't blow up the prompt."""
    if not text:
        return ""
    t = re.sub(r"(?is)<(style|script)[^>]*>.*?</\1>", " ", text)
    t = re.sub(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=\s]+", " ", t)
    t = re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[A-Za-z0-9+/=]{200,}", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t).strip()
    return t[:limit]


def _claude(prompt: str, max_tokens: int = 1024) -> str:
    if claude is None:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    msg = claude.messages.create(model=MODEL, max_tokens=max_tokens,
                                 messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text.strip()


def extract_lead_response(reply_text: str, reply_snippet: str) -> str:
    """The lead's newest message only (no quoted thread, no our signatures)."""
    text = llm_safe(reply_text)
    if not text:
        return reply_snippet or ""
    if claude is None:
        # No LLM: keep everything above the first quoted-thread marker.
        cut = re.split(r"\n\s*(On .{5,200}wrote:|-{2,}\s*Original Message|From: .+@)", text, maxsplit=1)[0]
        return cut.strip()[:3500] or reply_snippet or ""
    prompt = f"""You are an email thread parser. Below is an email thread from an outbound campaign.
Our side sends from domains containing "stakehold" (Stakehold Fence Partners). The lead is the other person.

Return ONLY the lead's most recent message as plain text:
- no quoted earlier messages, no "On ... wrote:" lines, no part of our emails
- keep the lead's own signature if present
- no labels or explanations

Thread:
{text}"""
    try:
        out = _claude(prompt)
        return out if len(out) > 1 else (reply_snippet or text[:1500])
    except Exception as e:
        print(f"[extract] failed: {e}")
        return reply_snippet or text[:1500]


def is_auto_reply(text: str) -> bool:
    return bool(_AUTO_REPLY_RE.search(text or ""))


def classify_reply(lead_response: str) -> str:
    """Map the lead's reply to one Attio reply_status option."""
    if is_auto_reply(lead_response) and len(lead_response) < 1200:
        return "Out of Office"
    prompt = f"""A fence-company owner replied to a cold email from Stakehold Fence Partners, a group buying Florida fence
companies where the owner keeps running the business and keeps an ownership stake.

Classify the reply with exactly one label:
- Interested: open to talking, asks for a call or more info, gives a phone number or a time, asks questions about the deal
- Not Now: not now but maybe later (e.g. "reach out next year", "maybe in a few years", "too busy right now")
- Not Interested: declines, "no", not selling
- Wrong Person: not the owner / no longer there / points us to someone else
- Out of Office: automatic out-of-office or vacation reply
- Unsubscribed: asks to be removed, stop emailing, unsubscribe, angry "don't contact me"

Answer with the label only.

Reply:
{lead_response[:4000]}"""
    try:
        out = _claude(prompt, max_tokens=10)
        for s in STATUSES:
            if s.lower() in out.lower():
                return s
    except Exception as e:
        print(f"[classify] failed: {e}")
    return "Interested" if lead_response else "Not Interested"


def sender_first_name(eaccount: str) -> str:
    local = (eaccount or "").split("@")[0].lower()
    if local.startswith("jj"):
        return "JJ"
    if local.startswith("griffin"):
        return "Griffin"
    return local.split(".")[0].capitalize()


def owner_for_inbox(eaccount: str) -> str:
    return ATTIO_OWNER_JJ if (eaccount or "").lower().startswith("jj") else ATTIO_OWNER_GRIFFIN


DRAFT_PROMPT = """You are {sender}, a real person at Stakehold Fence Partners, answering a reply to your cold email.
Write like a busy, friendly person. Short. Plain words. Never sound like AI.

FACTS YOU MAY USE (use nothing else, never invent numbers, names, dates or details):
- Stakehold Fence Partners is building a group of Florida fence companies, backed by Exuma Capital Partners.
- Bringing on the first two or three partners in early 2027. Starting in Florida.
- Exuma is run by Anthony Perera, who started Air Pros USA with one truck and grew it into a seven-state home services
  company with more than 1,000 employees.
- Exuma's roofing group, Peak Roofing Partners, has brought on Florida companies like Action Roofing (Pensacola) and
  Skymark Roofing (Central Florida).
- It is a partnership, not an exit. Stakehold acquires the company; most of the value is paid to the owner at close,
  the rest becomes the owner's ownership stake in Stakehold. The exact split depends on what the owner wants.
- The owner keeps running the business: same name, same crew, same trucks. The group helps with the back office.
- A few years out the whole group sells and the owner's stake pays out again.
- Only for owners who want to stay and keep a stake. Not a fit for someone who wants to walk away.
- Speed: first call to LOI in about a week, LOI to close around 90 days.

GOAL: get a 20-minute call booked. Nothing else.
- Interested / questions: answer briefly from the facts (1-2 sentences max), then ask for a day and time that works
  and the best number to call. If they already gave a time or number, confirm it ("I'll call you at ... then").
- Valuation / price / multiple questions: no numbers by email; say real numbers come from a quick call.
- Not now / maybe later: thank them, say you'll check back in a few months, no pressure. Very short.
- Wrong person: thank them and ask who the right person is (owner), or confirm you'll reach out to the person they named.
- They said no, asked to stop, unsubscribe, out of office, or anything that should not get a reply: output exactly NO RESPONSE

STYLE: 2-5 short sentences. No em dashes, no semicolons, no exclamation marks, no "I hope this finds you well",
no "great question", no bullet points. Greeting "Hi <their first name>," if you know it.
Sign off with "Best," then "{sender}" on its own line.

Output ONLY the email body (greeting to signature), or NO RESPONSE.

Lead status: {status}
Lead's latest reply:
{lead_response}

Earlier thread (for context):
{thread}"""


def draft_reply(sender: str, status: str, lead_response: str, thread_text: str) -> str:
    if status in ("Not Interested", "Unsubscribed", "Out of Office"):
        return "NO RESPONSE"
    return _claude(DRAFT_PROMPT.format(sender=sender, status=status, lead_response=lead_response[:4000],
                                       thread=llm_safe(thread_text, 6000)))


# ---------------- Instantly ----------------

def _instantly(method: str, path: str, **kw) -> dict:
    r = requests.request(method, f"https://api.instantly.ai/api/v2{path}",
                         headers={"Authorization": f"Bearer {INSTANTLY_API_KEY}"}, timeout=30, **kw)
    r.raise_for_status()
    return r.json() if r.text else {}


def fetch_instantly_thread(campaign_id: str, lead_email: str) -> dict:
    """Latest email for this lead: reply_to_uuid, our sending account, thread html, quote line, first sent date."""
    params = {"lead": lead_email, "limit": 50}
    if campaign_id:
        params["campaign_id"] = campaign_id
    data = _instantly("GET", "/emails", params=params)
    emails = data.get("items", data) if isinstance(data, dict) else data
    if not emails:
        raise ValueError(f"no emails for lead={lead_email} campaign={campaign_id}")
    # Reply to / quote the LEAD's newest message, never one of our own replies.
    newest = next((e for e in emails if not is_own_address(e.get("from_address_email") or "")), emails[0])
    eaccount = next((e.get("eaccount") for e in emails if e.get("eaccount")), "")
    body = newest.get("body") or {}
    thread_html = body.get("html", "") if isinstance(body, dict) else str(body)
    if not thread_html and isinstance(body, dict) and body.get("text"):
        thread_html = body["text"].replace("\n", "<br>")
    from_address = newest.get("from_address_email") or ""
    wrote_line = ""
    ts = newest.get("timestamp_email") or newest.get("timestamp_created") or ""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        when = f"{dt:%a}, {dt:%b} {dt.day}, {dt.year} at {dt.hour % 12 or 12}:{dt:%M} {'AM' if dt.hour < 12 else 'PM'}"
        wrote_line = f"On {when} {from_address} wrote:" if from_address else f"On {when}, wrote:"
    except Exception:
        wrote_line = f"{from_address} wrote:" if from_address else ""
    # earliest email WE sent = first touch
    ours = [e for e in emails if is_own_address(e.get("from_address_email") or "")]
    sent_ts = [e.get("timestamp_email") or e.get("timestamp_created") for e in ours]
    sent_ts = sorted(t for t in sent_ts if t)
    thread_text = "\n\n---\n\n".join(
        f"From: {e.get('from_address_email', '')}\n" + llm_safe(
            ((e.get('body') or {}).get('text') if isinstance(e.get('body'), dict) else '') or
            ((e.get('body') or {}).get('html') if isinstance(e.get('body'), dict) else '') or '', 2500)
        for e in reversed(emails[:8]))
    return {"reply_to_uuid": newest.get("id"), "eaccount": eaccount, "thread_html": thread_html,
            "wrote_line": wrote_line, "first_sent": sent_ts[0][:10] if sent_ts else "",
            "thread_text": thread_text}


def instantly_lead(lead_email: str, campaign_id: str = "") -> dict:
    """Lead record (name, company, website, custom vars). Empty dict on failure."""
    try:
        body = {"search": lead_email, "limit": 5}
        if campaign_id:
            body["campaign"] = campaign_id
        items = _instantly("POST", "/leads/list", json=body).get("items", [])
        for it in items:
            if (it.get("email") or "").lower() == lead_email:
                return it
    except Exception as e:
        print(f"[instantly] lead lookup failed for {lead_email}: {e}")
    return {}


def send_instantly_reply(reply_to_uuid: str, eaccount: str, subject: str, body: str,
                         thread_html: str = "", wrote_line: str = "") -> dict:
    body = re.sub(r'<(https?://[^>\s]+)>', r'<a href="\1">\1</a>', body)
    full_html = "<div>" + body.replace("\n", "<br>") + "</div>"
    if thread_html:
        # Always a real quote block, so mail clients collapse it instead of showing it as body text.
        attr = f'<div dir="ltr" class="gmail_attr">{wrote_line}<br></div>' if wrote_line else ""
        full_html += (
            '<br><div class="gmail_quote">' + attr +
            '<blockquote class="gmail_quote" style="margin:0px 0px 0px 0.8ex;border-left:1px solid '
            f'rgb(204,204,204);padding-left:1ex">{thread_html}</blockquote></div>'
        )
    payload = {"reply_to_uuid": reply_to_uuid, "eaccount": eaccount, "subject": subject,
               "body": {"html": full_html}}
    r = requests.post("https://api.instantly.ai/api/v2/emails/reply",
                      headers={"Authorization": f"Bearer {INSTANTLY_API_KEY}", "Content-Type": "application/json"},
                      json=payload, timeout=30)
    print(f"[send_reply] Instantly status={r.status_code} body={r.text[:300]}")
    r.raise_for_status()
    return r.json()


# ---------------- Attio ----------------

def _attio(method: str, path: str, **kw) -> dict:
    last = None
    for attempt in range(3):
        r = requests.request(method, f"https://api.attio.com/v2{path}",
                             headers={"Authorization": f"Bearer {ATTIO_API_KEY}", "Content-Type": "application/json"},
                             timeout=30, **kw)
        if r.status_code < 500 and r.status_code != 429:
            if r.status_code >= 400:
                raise RuntimeError(f"Attio {method} {path} -> {r.status_code}: {r.text[:300]}")
            return r.json() if r.text else {}
        last = f"{r.status_code}: {r.text[:200]}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Attio {method} {path} failed after retries: {last}")


def _first(values: dict, slug: str):
    v = values.get(slug) or []
    if not v:
        return None
    x = v[0]
    return (x.get("option") or {}).get("title") or (x.get("status") or {}).get("title") or x.get("value") \
        or x.get("target_record_id")


def _clean_domain(value: str) -> str:
    """'https://www.Foo.com/x' -> 'foo.com'; emails, free-mail and junk -> ''."""
    v = (value or "").strip().lower()
    if "@" in v:
        v = v.split("@", 1)[1]
    v = re.sub(r"^https?://", "", v).split("/")[0].split("?")[0].removeprefix("www.")
    if not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", v) or v in _FREE_MAIL:
        return ""
    return v


def find_or_create_company(domain: str, name: str = "") -> str:
    if not domain:
        return ""
    rows = _attio("POST", "/objects/companies/records/query",
                  json={"filter": {"domains": {"domain": {"$eq": domain}}}, "limit": 1}).get("data", [])
    if rows:
        return rows[0]["id"]["record_id"]
    values = {"domains": [{"domain": domain}]}
    if name:
        values["name"] = name
    return _attio("POST", "/objects/companies/records", json={"data": {"values": values}})["data"]["id"]["record_id"]


def sync_to_attio(info: dict) -> dict:
    """Person (status + Instantly fields), company link, deal for Interested, note with the reply."""
    if not ATTIO_API_KEY:
        return {"skipped": "no ATTIO_API_KEY"}
    lead_email = info["lead_email"]
    status = info["status"]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lead = info.get("lead") or {}
    domain = _domain(lead_email)
    company_domain = domain if (domain and domain not in _FREE_MAIL) else _clean_domain(
        lead.get("website") or lead.get("company_domain") or "")
    company_id = find_or_create_company(company_domain, lead.get("company_name") or "")

    rows = _attio("POST", "/objects/people/records/query",
                  json={"filter": {"email_addresses": lead_email}, "limit": 1}).get("data", [])
    existing = rows[0]["values"] if rows else {}
    values = {}
    if info.get("is_reply"):
        values["last_reply"] = today
    if info.get("campaign_name"):
        values["instantly_campaign"] = info["campaign_name"]
    if info.get("eaccount"):
        values["sending_inbox"] = info["eaccount"]
    if info.get("is_reply") and not _first(existing, "first_reply"):
        values["first_reply"] = today
    if info.get("first_sent") and not _first(existing, "first_email_sent"):
        values["first_email_sent"] = info["first_sent"]
    cur = _first(existing, "reply_status")
    if status and (status not in SOFT_STATUSES or cur in (None, "Not Sent", "In Sequence")):
        values["reply_status"] = status
    if status == "Unsubscribed":
        values["opted_out"] = True
    if company_id and not existing.get("company"):
        values["company"] = [{"target_object": "companies", "target_record_id": company_id}]
    if not existing.get("name") and (lead.get("first_name") or lead.get("last_name")):
        fn, ln = lead.get("first_name") or "", lead.get("last_name") or ""
        values["name"] = [{"first_name": fn, "last_name": ln, "full_name": f"{fn} {ln}".strip()}]

    if rows:
        person_id = rows[0]["id"]["record_id"]
        _attio("PATCH", f"/objects/people/records/{person_id}", json={"data": {"values": values}})
    else:
        values["email_addresses"] = [lead_email]
        person_id = _attio("POST", "/objects/people/records",
                           json={"data": {"values": values}})["data"]["id"]["record_id"]

    deal_id = None
    if status == "Interested":
        deals = _attio("POST", "/objects/deals/records/query",
                       json={"filter": {"associated_people": {"target_record_id": person_id}}, "limit": 1}).get("data", [])
        if deals:
            deal_id = deals[0]["id"]["record_id"]
        else:
            short = ((lead.get("payload") or {}).get("short_name") or lead.get("company_name")
                     or company_domain or lead_email)
            dv = {
                "name": f"{short} - Stakehold",
                "stage": ATTIO_DEAL_STAGE,
                "sourcing_channel": ATTIO_SOURCING_CHANNEL,
                "owner": [{"referenced_actor_type": "workspace-member",
                           "referenced_actor_id": owner_for_inbox(info.get("eaccount", ""))}],
                "associated_people": [{"target_object": "people", "target_record_id": person_id}],
            }
            if company_id:
                dv["associated_company"] = [{"target_object": "companies", "target_record_id": company_id}]
            deal_id = _attio("POST", "/objects/deals/records", json={"data": {"values": dv}})["data"]["id"]["record_id"]

    if not info.get("lead_response"):
        return {"person_id": person_id, "company_id": company_id, "deal_id": deal_id}
    note = (f"Campaign: {info.get('campaign_name', '')}\nSent from: {info.get('eaccount', '')}\n"
            f"Status: {status or 'not labelled yet'}\n\nLead's reply:\n{info.get('lead_response', '')[:3500]}")
    _attio("POST", "/notes", json={"data": {
        "parent_object": "people", "parent_record_id": person_id, "format": "plaintext",
        "title": f"Instantly reply{f' ({status})' if status else ''} - {today}", "content": note}})
    return {"person_id": person_id, "company_id": company_id, "deal_id": deal_id}


def _attio_bg(info: dict):
    for attempt in range(3):
        try:
            res = sync_to_attio(info)
            print(f"[attio] synced {info['lead_email']}: {res}")
            return
        except Exception as e:
            print(f"[attio] attempt {attempt + 1} failed for {info['lead_email']}: {e}")
            time.sleep(10 * (attempt + 1))


# ---------------- Slack ----------------

def send_slack_message(blocks: list, text: str = "New reply") -> None:
    if not SLACK_WEBHOOK_URL:
        print("[slack] SLACK_WEBHOOK_URL not set; card not posted")
        return
    r = requests.post(SLACK_WEBHOOK_URL, json={"text": text, "blocks": blocks}, timeout=20)
    if r.status_code >= 300:
        print(f"[slack] post failed {r.status_code}: {r.text[:300]}")


def post_slack_chat(channel: str, thread_ts: str, text: str) -> dict:
    r = requests.post("https://slack.com/api/chat.postMessage",
                      headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}", "Content-Type": "application/json"},
                      json={"channel": channel, "thread_ts": thread_ts, "text": text}, timeout=20)
    r.raise_for_status()
    out = r.json()
    if not out.get("ok"):
        print(f"[slack] chat.postMessage error: {out}")
    return out


def fetch_slack_thread(channel: str, ts: str) -> dict:
    r = requests.get("https://slack.com/api/conversations.replies",
                     params={"channel": channel, "ts": ts, "limit": 20},
                     headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"}, timeout=20)
    r.raise_for_status()
    return r.json()


def _trim(s: str, n: int = 2900) -> str:
    return s if len(s) <= n else s[:n] + "…"


# ============================================================
# ROUTE 1: Incoming reply webhook (from Instantly)
# ============================================================

# ============================================================
# AUTO-REPLY POLLER
# Instantly sends no reply_received webhook for emails it tags as auto-replies
# ("Automatic reply: ..."). Every few minutes, look at received emails and post a
# Slack card for any that no webhook covered. Card only: no draft, no Attio write.
# ============================================================
AUTO_POLL_SECONDS = int(os.getenv("AUTO_POLL_SECONDS", "300"))
_webhook_replies: dict = {}   # lead_email -> time a reply_received webhook arrived
_poll_seen: set = set()       # Instantly email ids already handled by the poller
_campaign_names: dict = {}
_poller_started = False


def _ts(iso: str) -> float:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _campaign_name(cid: str) -> str:
    if cid and cid not in _campaign_names:
        try:
            _campaign_names[cid] = _instantly("GET", f"/campaigns/{cid}").get("name", "")
        except Exception:
            _campaign_names[cid] = ""
    return _campaign_names.get(cid, "")


def post_auto_reply_card(e: dict) -> None:
    lead_email = _bare_email(e.get("from_address_email") or e.get("lead") or "")
    body = e.get("body") or {}
    text = (body.get("text") if isinstance(body, dict) else "") or re.sub(
        r"<[^>]+>", " ", (body.get("html") if isinstance(body, dict) else str(body)) or "")
    text = extract_lead_response(text, e.get("content_preview", "")) or e.get("content_preview", "")
    subject = e.get("subject") or ""
    base = re.sub(r"^\s*(automatic reply|auto(-|\s)?reply|out of office( reply)?|autoreply)\s*:\s*", "", subject, flags=re.I)
    re_subject = base if base.lower().startswith("re:") else "Re: " + base
    lead = {}
    try:
        lead = instantly_lead(lead_email, e.get("campaign_id", ""))
    except Exception:
        pass
    company = (lead.get("payload") or {}).get("short_name") or lead.get("company_name") or ""
    website = lead.get("website") or lead.get("company_domain") or ""
    meta = {"reply_to_uuid": e.get("id"), "eaccount": e.get("eaccount", ""), "subject": re_subject,
            "lead_email": lead_email, "campaign_id": e.get("campaign_id", ""), "draft": ""}
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": f":robot_face: *Auto-reply from {lead_email}*"}},
        {"type": "section", "fields": [
            {"type": "mrkdwn", "text": f"*Campaign*\n{_campaign_name(e.get('campaign_id', '')) or '-'}"},
            {"type": "mrkdwn", "text": f"*Lead*\n{lead_email}"},
            {"type": "mrkdwn", "text": f"*Company*\n{company or '-'}"},
            {"type": "mrkdwn", "text": f"*Sent from*\n{e.get('eaccount') or '-'}"},
            {"type": "mrkdwn", "text": f"*Website*\n{website or '-'}"},
        ]},
        {"type": "context", "elements": [{"type": "mrkdwn", "text":
            f"Subject: {subject[:150]}  •  Instantly tagged this as an auto-reply. Not synced to Attio."}]},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": "*Auto-reply*\n" + _trim(text or "-")}},
        {"type": "actions", "elements": [
            {"type": "button", "text": {"type": "plain_text", "text": "Edit & send"},
             "action_id": "edit_reply", "value": json.dumps(meta)[:2000]},
            {"type": "button", "text": {"type": "plain_text", "text": "Dismiss"}, "style": "danger",
             "action_id": "dismiss", "value": json.dumps({"lead_email": lead_email})},
        ]},
    ]
    send_slack_message(blocks, text=f"Auto-reply from {lead_email}")


def _webhook_deliveries() -> dict:
    """lead_email -> list of times Instantly delivered a webhook for that lead (from Instantly's own log)."""
    out: dict = {}
    data = _instantly("GET", "/webhook-events", params={"limit": 100})
    for ev in data.get("items", []) if isinstance(data, dict) else []:
        if ev.get("success") and ev.get("lead_email"):
            out.setdefault(ev["lead_email"].lower(), []).append(_ts(ev.get("timestamp_created") or ""))
    return out


def poll_auto_replies_once(since: float, now: float = None) -> int:
    now = now or time.time()
    data = _instantly("GET", "/emails", params={"email_type": "received", "limit": 50})
    emails = data.get("items", []) if isinstance(data, dict) else data
    delivered = None
    posted = 0
    for e in emails:
        eid = e.get("id")
        created = _ts(e.get("timestamp_created") or "")
        lead_email = _bare_email(e.get("from_address_email") or e.get("lead") or "")
        if not eid or eid in _poll_seen or created < since or not e.get("campaign_id"):
            continue
        if not lead_email or is_own_address(lead_email):
            _poll_seen.add(eid)
            continue
        if now - created < 120:          # give Instantly's webhook time to arrive first
            continue
        if delivered is None:
            delivered = _webhook_deliveries()
        _poll_seen.add(eid)
        # Instantly's log says it already sent a webhook for this lead around this email: the
        # webhook produced the card, so skip. (Checked against Instantly, not process memory.)
        if _webhook_replies.get(lead_email, 0) >= created - 60 or any(
                created - 60 <= t <= created + 900 for t in delivered.get(lead_email, [])):
            continue
        try:
            post_auto_reply_card(e)
            posted += 1
            print(f"[poller] auto-reply card posted for {lead_email} ({e.get('subject', '')[:60]})", flush=True)
        except Exception as ex:
            _poll_seen.discard(eid)
            print(f"[poller] card failed for {lead_email}: {ex}")
    return posted


def _poller_loop():
    since = time.time()   # only emails that arrive after startup; nothing older is re-posted
    while True:
        time.sleep(AUTO_POLL_SECONDS)
        try:
            poll_auto_replies_once(since)
        except Exception as ex:
            print(f"[poller] error: {ex}")


def start_poller():
    global _poller_started
    if _poller_started or not (INSTANTLY_API_KEY and SLACK_WEBHOOK_URL) or AUTO_POLL_SECONDS <= 0:
        return
    _poller_started = True
    threading.Thread(target=_poller_loop, daemon=True).start()


@app.before_request
def _ensure_poller():
    start_poller()


@app.route("/webhook/incoming", methods=["POST"])
def incoming_reply():
    data = request.get_json(silent=True) or {}
    body = data.get("body", data) if isinstance(data.get("body"), dict) else data
    if WEBHOOK_SECRET and WEBHOOK_SECRET not in (request.args.get("secret"), body.get("secret")):
        return jsonify({"status": "forbidden"}), 403

    event = body.get("event_type") or "reply_received"
    if event != "reply_received" and event not in EVENT_STATUS:
        return jsonify({"status": "ignored", "event": event}), 200

    lead_email = _bare_email(str(body.get("lead_email", "")))
    if not lead_email or is_own_address(lead_email):
        return jsonify({"status": "ignored", "reason": "no lead / own address"}), 200

    # Instantly labelled the lead (Interested / Not Interested / OOO / Wrong Person / Unsubscribed ...):
    # update the status in Attio (and open a deal for Interested). No card, no note.
    if event in EVENT_STATUS:
        info = {"lead_email": lead_email, "status": EVENT_STATUS[event],
                "campaign_name": body.get("campaign_name", ""), "eaccount": body.get("email_account", ""),
                "first_sent": "", "lead": instantly_lead(lead_email, body.get("campaign_id", "")),
                "lead_response": "", "is_reply": False}
        if not body.get("_skip_attio"):
            threading.Thread(target=_attio_bg, args=(info,), daemon=True).start()
        return jsonify({"status": info["status"], "lead": lead_email, "event": event}), 200

    _webhook_replies[lead_email] = time.time()
    reply_snippet = body.get("reply_text_snippet", "")
    reply_text = body.get("reply_text") or body.get("reply_html") or reply_snippet
    campaign_name = body.get("campaign_name", "")
    campaign_id = body.get("campaign_id", "")
    subject = body.get("reply_subject") or body.get("subject") or "Re:"
    if not subject.lower().startswith("re:"):
        subject = "Re: " + subject

    # Instantly thread: reply_to_uuid + our inbox + thread html
    th = None
    for wait in (0, 3, 6):
        time.sleep(wait)
        try:
            th = fetch_instantly_thread(campaign_id, lead_email)
            break
        except Exception as e:
            print(f"[incoming] thread lookup failed for {lead_email}: {e}")
    if th is None:
        th = {"reply_to_uuid": body.get("email_id", ""), "eaccount": body.get("email_account", ""),
              "thread_html": "", "wrote_line": "", "first_sent": "", "thread_text": ""}
    if body.get("email_account") and not th.get("eaccount"):
        th["eaccount"] = body["email_account"]
    eaccount = th["eaccount"]

    lead_response = extract_lead_response(reply_text, reply_snippet)
    # Without Claude the status comes from Instantly's label event (separate webhook call), not from here.
    status = classify_reply(lead_response) if claude else None
    lead = instantly_lead(lead_email, campaign_id)
    sender = sender_first_name(eaccount)
    draft = "NO RESPONSE"
    if claude and SLACK_WEBHOOK_URL:
        try:
            draft = draft_reply(sender, status, lead_response, th.get("thread_text") or reply_text)
        except Exception as e:
            print(f"[draft] failed: {e}")

    payload_vars = lead.get("payload") or {}
    company = payload_vars.get("short_name") or lead.get("company_name") or ""
    website = lead.get("website") or lead.get("company_domain") or ""
    meta = {"reply_to_uuid": th["reply_to_uuid"], "eaccount": eaccount, "subject": subject,
            "lead_email": lead_email, "campaign_id": campaign_id}
    meta_send = dict(meta, draft=draft, wrote_line=th["wrote_line"], refetch_thread=True)
    meta_edit = dict(meta, draft=draft)

    fields = [
        {"type": "mrkdwn", "text": f"*Campaign*\n{campaign_name or '-'}"},
        {"type": "mrkdwn", "text": f"*Status*\n{STATUS_EMOJI.get(status, '')} {status or '-'}"},
        {"type": "mrkdwn", "text": f"*Lead*\n{lead_email}"},
        {"type": "mrkdwn", "text": f"*Company*\n{company or '-'}"},
        {"type": "mrkdwn", "text": f"*Sent from*\n{eaccount or '-'}"},
        {"type": "mrkdwn", "text": f"*Website*\n{website or '-'}"},
    ]
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn",
                                     "text": f"{STATUS_EMOJI.get(status, '')} *New reply from {lead_email}*"}},
        {"type": "section", "fields": fields},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": f"Subject: {subject[:150]}  •  Attio: syncing in the background"}]},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": "*Lead's reply*\n" + _trim(lead_response or reply_snippet or "-")}},
    ]
    no_reply = draft.strip().upper().startswith("NO RESPONSE")
    if no_reply:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text":
                       "*Suggested reply*\nNo reply recommended. Use Edit & send if you still want to respond."}})
    else:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "*Suggested reply*\n" + _trim(draft)}})
    buttons = []
    if not no_reply:
        buttons.append({"type": "button", "text": {"type": "plain_text", "text": "Send reply"}, "style": "primary",
                        "action_id": "send_reply", "value": json.dumps(meta_send)[:2000]})
    buttons += [
        {"type": "button", "text": {"type": "plain_text", "text": "Edit & send"},
         "action_id": "edit_reply", "value": json.dumps(meta_edit)[:2000]},
        {"type": "button", "text": {"type": "plain_text", "text": "Dismiss"}, "style": "danger",
         "action_id": "dismiss", "value": json.dumps({"lead_email": lead_email})},
    ]
    blocks.append({"type": "actions", "elements": buttons})
    # If the draft makes the button value too long, keep Send working by dropping it from Send (Edit still works).
    for b in buttons:
        if len(b["value"]) >= 2000 and b["action_id"] in ("send_reply", "edit_reply"):
            b["value"] = json.dumps(dict(meta, refetch_thread=True, draft_too_long=True))
    if SLACK_WEBHOOK_URL:
        try:
            send_slack_message(blocks, text=f"New reply from {lead_email} ({status or 'reply'})")
        except Exception as e:
            print(f"[slack] error: {e}")

    info = {"lead_email": lead_email, "status": status, "campaign_name": campaign_name, "eaccount": eaccount,
            "first_sent": th.get("first_sent", ""), "lead": lead, "lead_response": lead_response, "is_reply": True}
    if not body.get("_skip_attio"):
        threading.Thread(target=_attio_bg, args=(info,), daemon=True).start()
    return jsonify({"status": status, "lead": lead_email, "draft": draft[:200]}), 200


# ============================================================
# ROUTE 2: Slack interactive actions (button clicks)
# ============================================================

@app.route("/webhook/slack-actions", methods=["POST"])
def slack_actions():
    payload = json.loads(request.form.get("payload", "{}"))
    action = (payload.get("actions") or [{}])[0]
    action_id = action.get("action_id", "")
    meta = json.loads(action.get("value", "{}") or "{}")
    channel_id = payload.get("container", {}).get("channel_id", "")
    message_ts = payload.get("container", {}).get("message_ts", "")
    response_url = payload.get("response_url")
    lead_email = clean_slack_email(meta.get("lead_email", ""))
    eaccount = clean_slack_email(meta.get("eaccount", ""))

    if action_id == "send_reply":
        reply_uuid = meta.get("reply_to_uuid", "")
        key = f"{reply_uuid}:send"
        if key in _sent_replies:
            return "", 200
        _sent_replies.add(key)
        thread_html, wrote_line = "", meta.get("wrote_line", "")
        try:
            th = fetch_instantly_thread(meta.get("campaign_id", ""), lead_email)
            thread_html, wrote_line = th["thread_html"], th["wrote_line"] or wrote_line
        except Exception as e:
            print(f"[send_reply] thread refetch failed: {e}")
        try:
            if not (reply_uuid and eaccount and meta.get("draft")):
                raise ValueError("missing reply id, inbox or draft; use Edit & send")
            send_instantly_reply(reply_uuid, eaccount, meta.get("subject", "Re:"), meta["draft"], thread_html, wrote_line)
            msg = f":white_check_mark: Reply sent to {lead_email}"
        except Exception as e:
            _sent_replies.discard(key)
            msg = f":x: Failed to send reply to {lead_email}: {str(e)[:200]}"
        if response_url:
            requests.post(response_url, json={"replace_original": "false", "text": msg}, timeout=15)
        return "", 200

    if action_id == "edit_reply":
        thread_meta = json.dumps({k: meta.get(k) for k in ("reply_to_uuid", "subject", "campaign_id")}
                                 | {"eaccount": eaccount, "lead_email": lead_email})
        text = (":pencil2: *Edit the draft below and reply in this thread to send it.*\n\n"
                f"{meta.get('draft', '')}\n\nMETA: {thread_meta}")
        res = post_slack_chat(channel_id, message_ts, text)
        if not res.get("ok") and response_url:
            why = res.get("error", "unknown error")
            hint = " The bot isn't in this channel: type /invite @Stakehold Reply Bot here." if why == "not_in_channel" else ""
            requests.post(response_url, json={"replace_original": "false", "response_type": "ephemeral",
                                              "text": f":x: Couldn't open the edit thread ({why}).{hint}"}, timeout=15)
        return "", 200

    if action_id == "dismiss":
        if response_url:
            requests.post(response_url, json={"replace_original": "false",
                                              "text": f":x: Dismissed reply from {lead_email}"}, timeout=15)
        return "", 200

    return "", 200


# ============================================================
# ROUTE 3: Slack events (thread replies for edited drafts)
# ============================================================

@app.route("/webhook/slack-events", methods=["POST"])
def slack_events():
    data = request.get_json(silent=True) or {}
    if data.get("type") == "url_verification":
        return jsonify({"challenge": data["challenge"]}), 200
    event = data.get("event", {})
    if event.get("bot_id") or not event.get("thread_ts") or event.get("subtype"):
        return "", 200
    thread_ts, channel = event["thread_ts"], event["channel"]
    try:
        messages = fetch_slack_thread(channel, thread_ts).get("messages", [])
    except Exception as e:
        print(f"[slack_events] thread fetch failed: {e}")
        return "", 200
    meta_message = next((m for m in reversed(messages) if "META:" in (m.get("text") or "")), None)
    if not meta_message:
        return "", 200
    m = re.search(r"META: ({.+})", meta_message["text"])
    if not m:
        return "", 200
    meta = json.loads(m.group(1))
    reply_text = event.get("text", "")
    eaccount = clean_slack_email(meta.get("eaccount", ""))
    lead_email = clean_slack_email(meta.get("lead_email", ""))
    key = f"{meta.get('reply_to_uuid', '')}:{event.get('ts')}"
    if key in _sent_replies or not reply_text.strip():
        return "", 200
    _sent_replies.add(key)
    try:
        th = {}
        try:
            th = fetch_instantly_thread(meta.get("campaign_id", ""), lead_email)
        except Exception as e:
            print(f"[slack_events] thread fetch failed: {e}")
        send_instantly_reply(meta.get("reply_to_uuid", ""), eaccount, meta.get("subject", "Re:"),
                             clean_slack_email(reply_text), th.get("thread_html", ""), th.get("wrote_line", ""))
        post_slack_chat(channel, thread_ts, f":white_check_mark: Reply sent to {lead_email}")
    except Exception as e:
        print(f"[edit_send] failed: {e}")
        post_slack_chat(channel, thread_ts, f":x: Failed to send reply: {str(e)[:200]}")
    return "", 200


# ============================================================
# Health / checks
# ============================================================

@app.route("/attio/check", methods=["GET"])
def attio_check():
    out = {"attio_key_set": bool(ATTIO_API_KEY), "instantly_key_set": bool(INSTANTLY_API_KEY),
           "anthropic_key_set": bool(ANTHROPIC_API_KEY), "slack_webhook_set": bool(SLACK_WEBHOOK_URL),
           "slack_bot_token_set": bool(SLACK_BOT_TOKEN)}
    try:
        me = requests.get("https://api.attio.com/v2/self", headers={"Authorization": f"Bearer {ATTIO_API_KEY}"},
                          timeout=15).json()
        out["attio_workspace"] = me.get("workspace_name")
        stages = [s.get("title") for s in _attio("GET", "/objects/deals/attributes/stage/statuses").get("data", [])]
        out["deal_stage_valid"] = ATTIO_DEAL_STAGE in stages
        opts = [o.get("title") for o in _attio("GET", "/objects/people/attributes/reply_status/options").get("data", [])]
        out["reply_status_options_ok"] = all(s in opts for s in STATUSES)
    except Exception as e:
        out["attio_error"] = str(e)[:300]
    try:
        out["instantly_workspace"] = _instantly("GET", "/workspaces/current").get("name")
    except Exception as e:
        out["instantly_error"] = str(e)[:300]
    return jsonify(out), 200


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "stakehold-reply-bot"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
