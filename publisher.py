import datetime
import glob
import json
import os
import re
import sys
import requests
import config

BUFFER_ENDPOINTS = [
    "https://api.buffer.com/graphql",
    "https://api.buffer.com",
]

# هوية خادم/قارئ وسائط (مطابقة لطريقة فحص Buffer وليست متصفحاً)
FETCHER_UA = "Lavf/60.16.100"
UPLOAD_UA = "CortexLabPublisher/1.0"


def _resolve_future_peak_utc(preferred_iso: str = "") -> str:
    """
    يتحقق أن وقت الذروة المختار لا يزال في المستقبل (+15 دقيقة على الأقل).
    إذا فات الموعد أو كان فارغاً، يختار تلقائياً أقرب وقت ذروة قادم دون أي تدخل يدوي.
    """
    now = datetime.datetime.now(datetime.timezone.utc)
    min_future = now + datetime.timedelta(minutes=15)

    if preferred_iso:
        try:
            dt = datetime.datetime.strptime(preferred_iso.strip(), "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc
            )
            if dt >= min_future:
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass

    slots = list(getattr(config, "SCHEDULE_SLOTS_UTC", ["14:00", "18:00", "22:00"]))
    for day_offset in range(0, 4):
        day = (now + datetime.timedelta(days=day_offset)).date()
        for slot in slots:
            try:
                hh, mm = [int(x) for x in slot.split(":")]
            except Exception:
                hh, mm = 18, 0
            cand = datetime.datetime(
                day.year, day.month, day.day, hh, mm, 0, tzinfo=datetime.timezone.utc
            )
            if cand >= min_future:
                return cand.strftime("%Y-%m-%dT%H:%M:%SZ")

    return (now + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_local_mp4_ftyp(video_path: str) -> bool:
    """يتحقق من سلامة بصمة MP4 الثنائية (ftyp) محلياً قبل محاولة الرفع."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 100_000:
        return False
    with open(video_path, "rb") as f:
        head = f.read(32)
    return len(head) >= 12 and b"ftyp" in head


def _verify_remote_mp4_for_buffer(url: str) -> bool:
    """
    يحاكي فحص خادم Buffer نفسه:
    يطلب الرابط بهوية خادم عادية (بدون Chrome UA) ويتحقق من HTTP 200/206،
    وحجم الملف الحقيقي، وغياب صفحات HTML، ووجود بصمة ftyp.
    """
    headers = {
        "User-Agent": FETCHER_UA,
        "Range": "bytes=0-63",
        "Accept": "*/*",
    }
    try:
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=25) as resp:
            if resp.status_code not in (200, 206):
                print(f"[Bridge] Server-check HTTP {resp.status_code} for {url}")
                return False

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/json" in ctype or "text/plain" in ctype:
                print(f"[Bridge] Rejected non-video Content-Type ({ctype}) for {url}")
                return False

            # استخراج الحجم الكلي من Content-Range أو Content-Length
            total_size = 0
            crange = resp.headers.get("Content-Range") or ""
            m_tot = re.search(r"/(\d+)$", crange)
            if m_tot:
                total_size = int(m_tot.group(1))
            elif resp.headers.get("Content-Length", "").isdigit():
                total_size = int(resp.headers["Content-Length"])

            if resp.status_code == 206 and total_size and total_size < 100_000:
                print(f"[Bridge] Remote file too small ({total_size} bytes) for {url}")
                return False

            chunk = b""
            for part in resp.iter_content(chunk_size=64):
                if part:
                    chunk += part
                if len(chunk) >= 32:
                    break

            if len(chunk) >= 12 and b"ftyp" in chunk[:32]:
                print(
                    f"[Bridge] Verified Buffer-ready MP4 (HTTP {resp.status_code}, "
                    f"type={ctype or 'binary'}, size={total_size or 'stream'}): {url}"
                )
                return True

            print(f"[Bridge] Missing 'ftyp' signature in remote stream for {url}")
            return False
    except Exception as e:
        print(f"[Bridge] Verification failed for {url}: {str(e)[:140]}")
        return False


def _upload_cloudinary_optional(video_path: str) -> str:
    """اختياري: يعمل تلقائياً فقط إذا أضفت مفاتيح Cloudinary المجانية في GitHub Secrets."""
    cloud = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    preset = os.getenv("CLOUDINARY_UPLOAD_PRESET", "").strip()
    if not (cloud and preset):
        return ""
    with open(video_path, "rb") as f:
        resp = requests.post(
            f"https://api.cloudinary.com/v1_1/{cloud}/video/upload",
            data={"upload_preset": preset},
            files={"file": (os.path.basename(video_path), f, "video/mp4")},
            timeout=120,
        )
    if resp.status_code == 200:
        url = resp.json().get("secure_url")
        if url:
            return str(url).strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_tmpfile_link(video_path: str) -> str:
    """Cloudflare Workers CDN — رابط مباشر يبقى 7 أيام (حتى 100MB، بدون حساب)."""
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://tmpfile.link/api/upload",
            headers={"User-Agent": UPLOAD_UA},
            files={"file": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200:
        data = resp.json()
        url = data.get("downloadLink") or data.get("downloadLinkEncoded") or ""
        if url.startswith("https://"):
            return str(url).strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_catbox(video_path: str) -> str:
    """Catbox.moe — رابط MP4 مباشر وثابت (حتى 200MB، بدون حساب)."""
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://catbox.moe/user/api.php",
            headers={"User-Agent": UPLOAD_UA},
            data={"reqtype": "fileupload"},
            files={"fileToUpload": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200 and resp.text.strip().startswith("https://"):
        return resp.text.strip()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_tempfile_org(video_path: str) -> str:
    """tempfile.org — رابط تنزيل مباشر يبقى 48 ساعة (حتى 100MB، بدون حساب)."""
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://tempfile.org/api/upload/local",
            headers={"User-Agent": UPLOAD_UA},
            data={"expiryHours": "48"},
            files={"files": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200:
        data = resp.json()
        files = data.get("files") or []
        if files and files[0].get("id"):
            return f"https://tempfile.org/{files[0]['id']}/download"
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_sto_care(video_path: str) -> str:
    """sto.care — شبكة Edge سريعة تبقى 3 أيام (حتى 100MB، بدون حساب)."""
    fname = os.path.basename(video_path)
    with open(video_path, "rb") as f:
        resp = requests.put(
            f"https://ul.sto.care/{fname}",
            headers={
                "User-Agent": UPLOAD_UA,
                "Content-Type": "video/mp4",
                "Max-Days": "3",
            },
            data=f,
            timeout=90,
        )
    if resp.status_code in (200, 201):
        url = str(resp.json().get("url") or "").strip()
        if url.startswith("https://"):
            return url
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


def _upload_tmpfiles_org(video_path: str) -> str:
    """tmpfiles.org — رابط /dl/ مباشر كخيار احتياطي إضافي."""
    with open(video_path, "rb") as f:
        resp = requests.post(
            "https://tmpfiles.org/api/v1/upload",
            headers={"User-Agent": UPLOAD_UA},
            data={"expire": "21600"},
            files={"file": (os.path.basename(video_path), f, "video/mp4")},
            timeout=90,
        )
    if resp.status_code == 200:
        raw_url = str((resp.json().get("data") or {}).get("url") or "").strip()
        if raw_url.startswith("http"):
            direct = raw_url.replace("http://", "https://").replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
            return direct
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")


TEMP_HOSTS = [
    ("Cloudinary", _upload_cloudinary_optional),
    ("tmpfile.link", _upload_tmpfile_link),
    ("Catbox", _upload_catbox),
    ("tempfile.org", _upload_tempfile_org),
    ("sto.care", _upload_sto_care),
    ("tmpfiles.org", _upload_tmpfiles_org),
]


def iter_verified_temp_urls(video_path: str):
    """يجرب مستضيفات الـ CDN المجانية بالتتابع ولا يعتمد إلا الروابط الجاهزة لسحب Buffer."""
    for host_name, uploader in TEMP_HOSTS:
        try:
            url = uploader(video_path)
            if not url:
                continue
            print(f"[Bridge] Uploaded to {host_name}: {url}")
            if _verify_remote_mp4_for_buffer(url):
                yield host_name, url
        except Exception as e:
            print(f"[Bridge] {host_name} failed: {str(e)[:150]}")


class BufferGraphQLClient:
    """عميل Buffer GraphQL مع اكتشاف تلقائي للقنوات، بنية AssetInput، والجدولة التلقائية بالوقت."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.endpoint = None
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": UPLOAD_UA,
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
                  ofType {
                    name
                    kind
                    ofType { name kind }
                  }
                }
              }
            }
            enumValues { name }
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

    @staticmethod
    def _is_list_type(type_obj: dict) -> bool:
        cur = type_obj or {}
        while cur:
            if cur.get("kind") == "LIST":
                return True
            cur = cur.get("ofType")
        return False

    def _get_enum_values(self, type_name: str) -> list:
        info = self.inspect_type(type_name)
        return [str(v["name"]) for v in (info.get("enumValues") or []) if v.get("name")]

    @staticmethod
    def _pick_enum(values: list, keywords: tuple, exclude: tuple = ()) -> str:
        for kw in keywords:
            for v in values:
                low = v.lower()
                if kw in low and not any(ex in low for ex in exclude):
                    return v
        return ""

    def discover_channels(self) -> list:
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

        input_field_map = {}
        assets_field_obj = None
        for f in (input_info.get("inputFields") or []):
            input_field_map[f["name"]] = self._unwrap_type_name(f.get("type"))
            if f["name"] == "assets":
                assets_field_obj = f

        mode_enums = self._get_enum_values(input_field_map.get("mode", ""))
        sched_enums = self._get_enum_values(input_field_map.get("schedulingType", ""))

        assets_is_list = self._is_list_type(assets_field_obj.get("type")) if assets_field_obj else False
        asset_spec = self._discover_asset_spec(input_field_map.get("assets", ""), assets_is_list)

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
            "asset_spec": asset_spec,
            "mode_enums": mode_enums,
            "sched_enums": sched_enums,
            "selection_set": "\n    ".join(selections),
        }

    def _discover_asset_spec(self, asset_type_name: str, assets_is_list: bool) -> dict:
        if not asset_type_name:
            return {"assets_is_list": assets_is_list, "field": "video", "is_list": False, "url_key": "url", "is_scalar": False}

        asset_info = self.inspect_type(asset_type_name)
        fields = asset_info.get("inputFields") or []
        field_names = [f["name"] for f in fields]
        print(f"[Buffer] Discovered {asset_type_name} (assets_is_list={assets_is_list}) fields: {field_names}")

        chosen = None
        for preferred in ("video", "videos"):
            chosen = next((f for f in fields if f["name"] == preferred), None)
            if chosen:
                break
        if not chosen:
            chosen = next((f for f in fields if "video" in f["name"].lower()), None)
        if not chosen:
            return {"assets_is_list": assets_is_list, "field": "video", "is_list": False, "url_key": "url", "is_scalar": False}

        is_list = self._is_list_type(chosen.get("type"))
        inner_type = self._unwrap_type_name(chosen.get("type"))
        inner_info = self.inspect_type(inner_type)
        is_scalar = inner_info.get("kind") != "INPUT_OBJECT"

        url_key = "url"
        if not is_scalar:
            inner_fields = [f["name"] for f in (inner_info.get("inputFields") or [])]
            print(f"[Buffer] Discovered {inner_type} fields: {inner_fields} (is_list={is_list})")
            for cand in ("url", "sourceUrl", "videoUrl", "src"):
                if cand in inner_fields:
                    url_key = cand
                    break

        return {
            "assets_is_list": assets_is_list,
            "field": chosen["name"],
            "is_list": is_list,
            "url_key": url_key,
            "is_scalar": is_scalar,
        }

    @staticmethod
    def _build_video_assets(schema_info: dict, video_url: str):
        spec = schema_info.get("asset_spec") or {}
        field = spec.get("field", "video")
        item = video_url if spec.get("is_scalar") else {spec.get("url_key", "url"): video_url}
        asset_obj = {field: [item] if spec.get("is_list") else item}
        return [asset_obj] if spec.get("assets_is_list") else asset_obj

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
            yt_fields = {f["name"]: self._unwrap_type_name(f.get("type")) for f in (yt_info.get("inputFields") or [])}
            yt_meta = {}
            if "title" in yt_fields:
                yt_meta["title"] = title[:95]
            if "categoryId" in yt_fields:
                cat_type = yt_fields["categoryId"]
                cat_enums = self._get_enum_values(cat_type)
                if cat_enums:
                    picked_cat = self._pick_enum(cat_enums, ("science", "tech", "education", "entertainment"))
                    if picked_cat:
                        yt_meta["categoryId"] = picked_cat
                elif cat_type in ("Int", "Integer"):
                    yt_meta["categoryId"] = 28
                else:
                    yt_meta["categoryId"] = "28"
            if "madeForKids" in yt_fields:
                yt_meta["madeForKids"] = False
            if "privacy" in yt_fields:
                priv_enums = self._get_enum_values(yt_fields["privacy"])
                yt_meta["privacy"] = self._pick_enum(priv_enums, ("public",)) or "public"
            return {"youtube": yt_meta} if yt_meta else {}

        if "pinterest" in svc and "pinterest" in meta_fields:
            pin_info = self.inspect_type(meta_fields["pinterest"])
            pin_fields = {f["name"]: self._unwrap_type_name(f.get("type")) for f in (pin_info.get("inputFields") or [])}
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
        target_utc: str = "",
    ) -> tuple:
        in_fields = schema_info["input_fields"]
        mode_enums = schema_info.get("mode_enums") or []
        sched_enums = schema_info.get("sched_enums") or []
        svc = service.lower()

        if svc in ("twitter", "x"):
            text_body = f"{title}\n\n{description}"[:265]
        elif "threads" in svc:
            text_body = f"{title}\n\n{description}"[:470]
        else:
            text_body = description[:4500]

        common = {}
        if "channelId" in in_fields:
            common["channelId"] = channel_id
        if "text" in in_fields:
            common["text"] = text_body
        if "assets" in in_fields:
            common["assets"] = self._build_video_assets(schema_info, video_url)

        auto_sched = self._pick_enum(sched_enums, ("automatic", "auto")) or "automatic"
        if "schedulingType" in in_fields:
            common["schedulingType"] = auto_sched

        time_field = next((k for k in ("dueAt", "scheduledAt", "publishAt") if k in in_fields), None)
        custom_mode = self._pick_enum(mode_enums, ("customscheduled", "custom", "schedule"), exclude=("queue",)) or "customScheduled"
        now_mode = self._pick_enum(mode_enums, ("sharenow", "publishnow", "now")) or "shareNow"
        queue_mode = self._pick_enum(mode_enums, ("addtoqueue", "queue")) or "addToQueue"

        meta = self._build_metadata_for_service(schema_info, service, title, description)
        attempts = []

        if time_field and target_utc:
            custom_base = dict(common)
            custom_base[time_field] = target_utc
            if "mode" in in_fields:
                custom_base["mode"] = custom_mode
            if meta:
                p_full = dict(custom_base)
                p_full["metadata"] = meta
                attempts.append((f"auto_peak_full@{target_utc}", p_full))
            attempts.append((f"auto_peak_min@{target_utc}", custom_base))

        now_base = dict(common)
        if "mode" in in_fields:
            now_base["mode"] = now_mode
        if meta:
            p_now_full = dict(now_base)
            p_now_full["metadata"] = meta
            attempts.append(("auto_share_now_full", p_now_full))
        attempts.append(("auto_share_now_min", now_base))

        queue_base = dict(common)
        if "mode" in in_fields:
            queue_base["mode"] = queue_mode
        attempts.append(("auto_queue_min", queue_base))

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
                    return True, f"{post_obj['id']} ({mode_label})"
                if cp.get("id"):
                    return True, f"{cp['id']} ({mode_label})"
                if "Success" in typename:
                    return True, f"{typename} ({mode_label})"

                last_error = f"{typename}: {cp.get('message', cp)}"
                print(f"[Buffer] ({service}/{mode_label}) rejected: {last_error}")

                # إذا لم يستطع Buffer قراءة رابط الفيديو نفسه، انتقل فوراً للمستضيف التالي
                low_err = last_error.lower()
                if "could not be read from its url" in low_err or "unable to fetch" in low_err:
                    break
            except Exception as e:
                last_error = str(e)[:220]
                print(f"[Buffer] ({service}/{mode_label}) request failed: {last_error}")

        return False, last_error


def _load_oldest_queued_item() -> tuple:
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
    desc = (metadata.get("description") or f"{title} #shorts #satisfying #simulation #polyrhythm").strip()
    pinned = (metadata.get("pinned_comment") or "").strip()

    if pinned and pinned.lower() not in desc.lower():
        full_desc = f"{desc}\n\n💬 {pinned}"
    else:
        full_desc = desc

    metadata["title"] = title
    metadata["full_description"] = full_desc
    metadata["resolved_publish_utc"] = _resolve_future_peak_utc(metadata.get("optimal_publish_utc", ""))
    return video_path, meta_path, metadata


def _cleanup_published_files(video_path: str, meta_path: str):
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

    target_utc = meta["resolved_publish_utc"]
    print(
        f"[Publisher] Selected oldest queued video: {video_path} | "
        f"Title: {meta['title']} | Auto-Schedule UTC: {target_utc}"
    )

    if not _check_local_mp4_ftyp(video_path):
        raise RuntimeError(f"Local video failed MP4 ftyp integrity check: {video_path}")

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

    yt_channel = yt_channels[0]
    published_yt = False
    verified_url = None
    last_yt_err = "All CDN hosts failed."

    for host_name, temp_url in iter_verified_temp_urls(video_path):
        print(f"[Publisher] Auto-scheduling YouTube Short via {host_name} for {target_utc}...")
        ok, info = client.schedule_video_post(
            schema_info=schema_info,
            channel_id=yt_channel["id"],
            service=yt_channel.get("service", "youtube"),
            video_url=temp_url,
            title=meta["title"],
            description=meta["full_description"],
            target_utc=target_utc,
        )
        if ok:
            print(f"[Publisher] SUCCESS! YouTube Short auto-scheduled in Buffer: {info}")
            published_yt = True
            verified_url = temp_url
            break
        last_yt_err = f"{host_name}: {info}"
        print(f"[Publisher] Buffer rejected URL from {host_name}; trying next host...")

    if not published_yt:
        raise RuntimeError(f"Failed to auto-publish YouTube Short on Buffer. Last error: {last_yt_err}")

    for ch in promo_channels:
        svc = str(ch.get("service", "social"))
        print(f"[Promo] Auto cross-posting to {svc} ({ch.get('displayName') or ch.get('name')})...")
        ok, info = client.schedule_video_post(
            schema_info=schema_info,
            channel_id=ch["id"],
            service=svc,
            video_url=verified_url,
            title=meta["title"],
            description=meta["full_description"],
            target_utc=target_utc,
        )
        if ok:
            print(f"[Promo] Auto-scheduled on {svc}: {info}")
        else:
            print(f"[Promo] Non-fatal skip on {svc}: {info}")

    _cleanup_published_files(video_path, meta_path)
    print("[Publisher] Stage 2 completed cleanly.")


if __name__ == "__main__":
    main()
