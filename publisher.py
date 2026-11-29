import glob
import json
import os
import sys
import requests
import config

BUFFER_ENDPOINTS = [
    "https://api.buffer.com/graphql",
    "https://api.buffer.com",
]

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def _check_local_mp4_ftyp(video_path: str) -> bool:
    """يتحقق من سلامة بصمة MP4 الثنائية (ftyp) محلياً قبل محاولة الرفع."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 100_000:
        return False
    with open(video_path, "rb") as f:
        head = f.read(32)
    return len(head) >= 12 and b"ftyp" in head


def _verify_remote_mp4_ftyp(url: str) -> bool:
    """يتحقق فعلياً أن الرابط المؤقت يعيد ملف MP4 حقيقياً (بصمة ftyp) وليس صفحة HTML."""
    headers = {
        "User-Agent": BROWSER_UA,
        "Range": "bytes=0-63",
        "Accept": "*/*",
    }
    try:
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=25) as resp:
            if resp.status_code not in (200, 206):
                print(f"[Bridge] Remote check HTTP {resp.status_code} for {url}")
                return False

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/json" in ctype:
                print(f"[Bridge] Rejected non-media Content-Type ({ctype}) for {url}")
                return False

            chunk = b""
            for part in resp.iter_content(chunk_size=64):
                if part:
                    chunk += part
                if len(chunk) >= 32:
                    break

            if len(chunk) >= 12 and b"ftyp" in chunk[:32]:
                print(f"[Bridge] Verified remote MP4 (ftyp OK): {url}")
                return True

            print(f"[Bridge] Missing 'ftyp' signature in remote stream for {url}")
            return False
    except Exception as e:
        print(f"[Bridge] Verification failed for {url}: {str(e)[:140]}")
        return False


def _upload_litterbox(video_path: str) -> str:
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://litterbox.catbox.moe/resources/internals/api.php",
            headers={
                "User-Agent": BROWSER_UA,
                "Referer": "https://litterbox.catbox.moe/",
                "Origin": "https://litterbox.catbox.moe",
            },
            data={"reqtype": "fileupload", "time": "24h"},
            files={"fileToUpload": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200 and resp.text.strip().startswith("https://"):
        return resp.text.strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_uguu(video_path: str) -> str:
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://uguu.se/upload",
            headers={"User-Agent": BROWSER_UA},
            files={"files[]": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200:
        data = resp.json()
        files = data.get("files") or []
        if files and files[0].get("url"):
            return str(files[0]["url"]).strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_pomf(video_path: str) -> str:
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://pomf.lain.la/upload.php",
            headers={"User-Agent": BROWSER_UA},
            files={"files[]": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200:
        data = resp.json()
        files = data.get("files") or []
        if files and files[0].get("url"):
            return str(files[0]["url"]).strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_0x0(video_path: str) -> str:
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://0x0.st",
            headers={"User-Agent": "PawComedyPublisher/1.0"},
            files={"file": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200 and resp.text.strip().startswith("https://"):
        return resp.text.strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_pixeldrain(video_path: str) -> str:
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://pixeldrain.com/api/file",
            headers={"User-Agent": BROWSER_UA},
            files={"file": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code in (200, 201):
        file_id = resp.json().get("id")
        if file_id:
            return f"https://pixeldrain.com/api/file/{file_id}?download"
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


TEMP_HOSTS = [
    ("Litterbox", _upload_litterbox),
    ("Uguu", _upload_uguu),
    ("Pomf", _upload_pomf),
    ("0x0.st", _upload_0x0),
    ("Pixeldrain", _upload_pixeldrain),
]


def iter_verified_temp_urls(video_path: str):
    """يجرب المستضيفين المجانيين بالتتابع ولا يعتمد إلا الروابط التي تجتاز فحص بصمة ftyp."""
    for host_name, uploader in TEMP_HOSTS:
        try:
            print(f"[Bridge] Uploading to {host_name}...")
            url = uploader(video_path)
            if url and _verify_remote_mp4_ftyp(url):
                yield host_name, url
        except Exception as e:
            print(f"[Bridge] {host_name} failed: {str(e)[:150]}")


class BufferGraphQLClient:
    """عميل Buffer GraphQL مع اكتشاف تلقائي لنقطة الاتصال والقنوات وبنية الـ Schema."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.endpoint = None
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "PawComedyPublisher/1.0",
        }
        self._type_cache = {}

    def execute(self, query: str, variables: dict = None) -> dict:
        if not self.endpoint:
            self._detect_endpoint()

        payload = {"query": query}
        if variables:
            payload["variables"] = variables

        resp = requests.post(self.endpoint, headers=self.headers, json=payload, timeout=45)
        if resp.status_code != 200:
            raise RuntimeError(f"Buffer HTTP {resp.status_code}: {resp.text[:250]}")
        return resp.json()

    def _detect_endpoint(self):
        probe_q = "{ __schema { queryType { name } } }"
        last_err = ""
        for ep in BUFFER_ENDPOINTS:
            try:
                resp = requests.post(ep, headers=self.headers, json={"query": probe_q}, timeout=20)
                if resp.status_code == 200 and "data" in resp.json():
                    self.endpoint = ep
                    print(f"[Buffer] Connected GraphQL endpoint: {ep}")
                    return
                last_err = f"{ep} -> HTTP {resp.status_code}: {resp.text[:150]}"
            except Exception as e:
                last_err = f"{ep} -> {e}"
        raise RuntimeError(f"Could not connect to Buffer GraphQL API ({last_err})")

    def inspect_type(self, type_name: str) -> dict:
        if not type_name:
            return {}
        if type_name in self._type_cache:
            return self._type_cache[type_name]

        q = """
        query InspectType($name: String!) {
          __type(name: $name) {
            name
            kind
            inputFields {
              name
              type {
                name
                kind
                ofType {
                  name
                  kind
                  ofType { name kind }
                }
              }
            }
            possibleTypes {
              name
              fields { name }
            }
            fields { name }
          }
        }
        """
        res = self.execute(q, {"name": type_name})
        tinfo = (res.get("data") or {}).get("__type") or {}
        self._type_cache[type_name] = tinfo
        return tinfo

    @staticmethod
    def _unwrap_type_name(type_obj: dict) -> str:
        cur = type_obj or {}
        while cur:
            if cur.get("name"):
                return cur["name"]
            cur = cur.get("ofType")
        return ""

    def discover_channels(self) -> list:
        """يكتشف جميع القنوات النشطة المربوطة بحسابك في Buffer تلقائياً."""
        # المحاولة 1: مسار المنظمات القياسي (account -> organizations -> channels)
        org_q = """
        query {
          account {
            organizations {
              id
              name
            }
          }
        }
        """
        channels = []
        try:
            org_res = self.execute(org_q)
            orgs = ((org_res.get("data") or {}).get("account") or {}).get("organizations") or []
            for org in orgs:
                org_id = org.get("id")
                if not org_id:
                    continue
                ch_q = """
                query GetChannels($orgId: OrganizationId!) {
                  channels(input: { organizationId: $orgId }) {
                    id
                    name
                    service
                    displayName
                    isDisconnected
                  }
                }
                """
                ch_res = self.execute(ch_q, {"orgId": org_id})
                if ch_res.get("errors"):
                    # بديل في حال كان نوع المتغير ID! بدلاً من OrganizationId!
                    ch_q_alt = """
                    query GetChannelsAlt($orgId: ID!) {
                      channels(input: { organizationId: $orgId }) {
                        id
                        name
                        service
                        displayName
                        isDisconnected
                      }
                    }
                    """
                    ch_res = self.execute(ch_q_alt, {"orgId": org_id})

                for ch in (ch_res.get("data") or {}).get("channels") or []:
                    if not ch.get("isDisconnected", False):
                        channels.append(ch)
        except Exception as e:
            print(f"[Buffer] Primary channel discovery note: {e}")

        # المحاولة 2 (الاحتياطية): جلب القنوات مباشرة بدون متغير منظمة
        if not channels:
            try:
                direct_q = "{ channels { id name service displayName isDisconnected } }"
                res = self.execute(direct_q)
                for ch in (res.get("data") or {}).get("channels") or []:
                    if not ch.get("isDisconnected", False):
                        channels.append(ch)
            except Exception as e:
                print(f"[Buffer] Direct channel discovery note: {e}")

        return channels

    def discover_create_post_schema(self) -> dict:
        """يفحص بنية mutation createPost الحية لضبط الحقول تلقائياً دون أخطاء Schema."""
        q = """
        {
          __schema {
            mutationType {
              fields {
                name
                args {
                  name
                  type { name kind ofType { name kind } }
                }
                type { name kind ofType { name kind } }
              }
            }
          }
        }
        """
        res = self.execute(q)
        m_fields = (((res.get("data") or {}).get("__schema") or {}).get("mutationType") or {}).get("fields") or []
        cp_field = next((f for f in m_fields if f.get("name") == "createPost"), None)
        if not cp_field:
            raise RuntimeError("Mutation 'createPost' was not found in Buffer GraphQL schema.")

        input_arg = next((a for a in cp_field.get("args", []) if a.get("name") == "input"), None)
        input_type_name = self._unwrap_type_name(input_arg.get("type")) if input_arg else "CreatePostInput"
        return_type_name = self._unwrap_type_name(cp_field.get("type"))

        input_info = self.inspect_type(input_type_name)
        return_info = self.inspect_type(return_type_name)

        input_field_map = {
            f["name"]: self._unwrap_type_name(f.get("type"))
            for f in (input_info.get("inputFields") or [])
        }

        # بناء selection set ديناميكي يطابق أنواع الاستجابة الفعلية (Success + Errors)
        selections = ["__typename"]
        if return_info.get("kind") in ("UNION", "INTERFACE") and return_info.get("possibleTypes"):
            for pt in return_info["possibleTypes"]:
                pt_name = pt["name"]
                pt_fields = {f["name"] for f in (pt.get("fields") or [])}
                sub = []
                if "post" in pt_fields:
                    sub.append("post { id }")
                if "message" in pt_fields:
                    sub.append("message")
                if sub:
                    selections.append(f"... on {pt_name} {{ {' '.join(sub)} }}")
        else:
            obj_fields = {f["name"] for f in (return_info.get("fields") or [])}
            if "post" in obj_fields:
                selections.append("post { id }")
            if "id" in obj_fields:
                selections.append("id")
            if "message" in obj_fields:
                selections.append("message")

        return {
            "input_type_name": input_type_name,
            "input_fields": input_field_map,
            "selection_set": "\n    ".join(selections),
        }

    def _build_metadata_for_service(self, schema_info: dict, service: str, title: str, description: str) -> dict:
        meta_type = schema_info["input_fields"].get("metadata")
        if not meta_type:
            return {}
        meta_info = self.inspect_type(meta_type)
        meta_fields = {
            f["name"]: self._unwrap_type_name(f.get("type"))
            for f in (meta_info.get("inputFields") or [])
        }

        svc = service.lower()
        if "youtube" in svc and "youtube" in meta_fields:
            yt_info = self.inspect_type(meta_fields["youtube"])
            yt_fields = {f["name"] for f in (yt_info.get("inputFields") or [])}
            yt_meta = {}
            if "title" in yt_fields:
                yt_meta["title"] = title[:95]
            if "categoryId" in yt_fields:
                yt_meta["categoryId"] = "23"  # فئة الكوميديا في يوتيوب
            if "madeForKids" in yt_fields:
                yt_meta["madeForKids"] = False
            if "privacy" in yt_fields:
                yt_meta["privacy"] = "public"
            return {"youtube": yt_meta} if yt_meta else {}

        if "pinterest" in svc and "pinterest" in meta_fields:
            pin_info = self.inspect_type(meta_fields["pinterest"])
            pin_fields = {f["name"] for f in (pin_info.get("inputFields") or [])}
            pin_meta = {}
            if "title" in pin_fields:
                pin_meta["title"] = title[:95]
            return {"pinterest": pin_meta} if pin_meta else {}

        return {}

    def schedule_video_post(
        self,
        schema_info: dict,
        channel_id: str,
        service: str,
        video_url: str,
        title: str,
        description: str,
    ) -> tuple:
        """يجدول الفيديو في طابور Buffer للوقت المثالي مع محاولة بديلة مبسطة عند رفض أي حقل metadata."""
        in_fields = schema_info["input_fields"]
        svc = service.lower()

        # تكييف طول النص حسب المنصة
        if svc in ("twitter", "x"):
            text_body = f"{title}\n\n{description}"[:265]
        elif "threads" in svc:
            text_body = f"{title}\n\n{description}"[:470]
        else:
            text_body = description[:4500]

        base_input = {}
        if "channelId" in in_fields:
            base_input["channelId"] = channel_id
        if "text" in in_fields:
            base_input["text"] = text_body
        if "schedulingType" in in_fields:
            base_input["schedulingType"] = "automatic"
        if "mode" in in_fields:
            base_input["mode"] = "addToQueue"
        if "assets" in in_fields:
            base_input["assets"] = {"videos": [{"url": video_url}]}

        meta = self._build_metadata_for_service(schema_info, service, title, description)
        attempts = []
        if meta:
            with_meta = dict(base_input)
            with_meta["metadata"] = meta
            attempts.append(("full", with_meta))
        attempts.append(("minimal", base_input))

        mutation = f"""
        mutation CreatePost($input: {schema_info['input_type_name']}!) {{
          createPost(input: $input) {{
            {schema_info['selection_set']}
          }}
        }}
        """

        last_error = "Unknown Buffer response"
        for mode_label, payload_input in attempts:
            try:
                res = self.execute(mutation, {"input": payload_input})
                if res.get("errors"):
                    last_error = str(res["errors"])[:240]
                    print(f"[Buffer] ({service}/{mode_label}) GraphQL errors: {last_error}")
                    continue

                cp = (res.get("data") or {}).get("createPost") or {}
                typename = str(cp.get("__typename", ""))
                post_obj = cp.get("post")

                if post_obj and post_obj.get("id"):
                    return True, str(post_obj["id"])
                if cp.get("id"):
                    return True, str(cp["id"])
                if "Success" in typename:
                    return True, typename

                last_error = f"{typename}: {cp.get('message', cp)}"
                print(f"[Buffer] ({service}/{mode_label}) rejected: {last_error}")
            except Exception as e:
                last_error = str(e)[:220]
                print(f"[Buffer] ({service}/{mode_label}) request failed: {last_error}")

        return False, last_error


def _load_oldest_queued_item() -> tuple:
    """يسحب أقدم فيديو جاهز من Ready_To_Publish/ بنظام الطابور FIFO."""
    if not os.path.isdir(config.QUEUE_DIR):
        return None, None, None

    mp4_files = sorted(glob.glob(os.path.join(config.QUEUE_DIR, "*.mp4")))
    if not mp4_files:
        return None, None, None

    video_path = mp4_files[0]
    meta_path = os.path.splitext(video_path)[0] + ".json"

    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    title = (metadata.get("title") or os.path.splitext(os.path.basename(video_path))[0]).strip()
    desc = (metadata.get("description") or f"{title} #shorts #funnyanimals").strip()
    pinned = (metadata.get("pinned_comment") or "").strip()

    # دمج سؤال التفاعل داخل الوصف إذا لم يكن مضمّناً لرفع التعليقات والـ Watch Time
    if pinned and pinned.lower() not in desc.lower():
        full_desc = f"{desc}\n\n💬 {pinned}"
    else:
        full_desc = desc

    metadata["title"] = title
    metadata["full_description"] = full_desc
    return video_path, meta_path, metadata


def _cleanup_published_files(video_path: str, meta_path: str):
    """يحذف الفيديو وملف بياناته تلقائياً من المستودع بعد نجاح الجدولة في Buffer."""
    for p in (video_path, meta_path):
        if p and os.path.exists(p):
            os.remove(p)
            print(f"[Cleanup] Removed published file: {p}")


def main():
    if config.PAUSE_PIPELINE:
        print("[Publisher] PAUSE_PIPELINE is enabled. Fast Early-Exit.")
        sys.exit(0)

    if not config.BUFFER_API_KEY:
        print("[Publisher] BUFFER_API_KEY is not set yet. Skipping publish cleanly.")
        sys.exit(0)

    video_path, meta_path, meta = _load_oldest_queued_item()
    if not video_path:
        print("[Publisher] Ready_To_Publish queue is empty. Fast Early-Exit.")
        sys.exit(0)

    print(f"[Publisher] Selected oldest queued video: {video_path} | Title: {meta['title']}")

    if not _check_local_mp4_ftyp(video_path):
        raise RuntimeError(f"Local video failed MP4 ftyp integrity check: {video_path}")

    # 1. الاتصال بـ Buffer واكتشاف القنوات وبنية الـ Schema تلقائياً
    client = BufferGraphQLClient(config.BUFFER_API_KEY)
    channels = client.discover_channels()
    if not channels:
        raise RuntimeError("No active connected channels found in your Buffer account.")

    print("[Publisher] Discovered Buffer channels:")
    for ch in channels:
        print(f"  - {ch.get('service')} | {ch.get('displayName') or ch.get('name')} ({ch.get('id')})")

    yt_channels = [c for c in channels if "youtube" in str(c.get("service", "")).lower()]
    promo_channels = [
        c for c in channels
        if any(
            s in str(c.get("service", "")).lower()
            for s in ("pinterest", "threads", "twitter", "x", "tiktok", "instagram", "facebook", "bluesky")
        )
    ]

    if not yt_channels:
        raise RuntimeError(
            "No YouTube channel connected to Buffer! Connect your YouTube channel in Buffer first."
        )

    schema_info = client.discover_create_post_schema()

    # 2. رفع الفيديو عبر جسر الاستضافة المؤقتة بفحص ftyp والتبديل التلقائي عند رفض أي رابط
    yt_channel = yt_channels[0]
    published_yt = False
    verified_url = None
    last_yt_err = "All temporary hosts failed."

    for host_name, temp_url in iter_verified_temp_urls(video_path):
        print(f"[Publisher] Scheduling YouTube Short via {host_name}...")
        ok, info = client.schedule_video_post(
            schema_info=schema_info,
            channel_id=yt_channel["id"],
            service=yt_channel.get("service", "youtube"),
            video_url=temp_url,
            title=meta["title"],
            description=meta["full_description"],
        )
        if ok:
            print(f"[Publisher] SUCCESS! YouTube Short queued in Buffer (Post ID: {info})")
            published_yt = True
            verified_url = temp_url
            break
        last_yt_err = f"{host_name}: {info}"
        print(f"[Publisher] Buffer rejected URL from {host_name}; trying next host...")

    if not published_yt:
        raise RuntimeError(f"Failed to schedule YouTube Short on Buffer. Last error: {last_yt_err}")

    # 3. ترويج عضوي تلقائي على القنوات المجانية الإضافية المربوطة في Buffer (اختياري دون تعطيل النشر)
    for ch in promo_channels:
        svc = str(ch.get("service", "social"))
        print(f"[Promo] Cross-posting to free Buffer channel: {svc} ({ch.get('displayName') or ch.get('name')})...")
        ok, info = client.schedule_video_post(
            schema_info=schema_info,
            channel_id=ch["id"],
            service=svc,
            video_url=verified_url,
            title=meta["title"],
            description=meta["full_description"],
        )
        if ok:
            print(f"[Promo] Queued on {svc} (Post ID: {info})")
        else:
            print(f"[Promo] Non-fatal skip on {svc}: {info}")

    # 4. تنظيف المستودع تلقائياً بعد تأكيد الجدولة
    _cleanup_published_files(video_path, meta_path)
    print("[Publisher] Stage 2 completed cleanly.")


if __name__ == "__main__":
    main()
