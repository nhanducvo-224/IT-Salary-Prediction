import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

USD_TO_VND_MILLION = 0.0254
SALARY_MIN_MIL = 1.5
SALARY_MAX_MIL = 100.0

NON_IT_TITLE_RE = re.compile(
    r"(?:kinh doanh|\bsales?\b|\btelesales?\b|bán hàng|chăm sóc khách hàng|\bcskh\b|"
    r"tuyển dụng|kế toán|digital marketing|content creator|livestream|ngành hàng|"
    r"phát triển thị trường|graphic design|thiết kế đồ họa|designer\s*pod|thiết kế\s*pod|"
    r"creative designer|designer event|video editor|photo\s*&\s*design|thiết kế giày|"
    r"thiết kế in|3d\s*design|thiết kế\s*3d|thiết kế kiến trúc|nhân viên thiết kế|"
    r"chuyên viên thiết kế|thực tập sinh thiết kế|máy\s*cnc|vận hành\s*cnc|"
    r"phay\s*tiện\s*cnc|mastercam|cad/cam|nhân viên tư vấn|business development|"
    r"user acquisition|giảng viên|giáo viên|tư vấn thiết kế website|"
    r"tư vấn giải pháp cntt|trainer cum|subject matter expert)",
    flags=re.IGNORECASE,
)

NON_IT_SPEC_RE = re.compile(
    r"(?:thiết kế đồ họa|graphic design|animation design|thợ phay|kỹ sư lập trình máy|"
    r"kỹ sư cơ khí|vận hành sản xuất|direct sales|telesales|online sales|sales it|"
    r"kinh doanh phần mềm|kinh doanh domain|chăm sóc khách hàng|3d modeler)",
    flags=re.IGNORECASE,
)

SPAM_COMPANY_RE = re.compile(r"nasani", flags=re.IGNORECASE)

SALARY_LEAK_RE = re.compile(
    r"(?:"
    r"(?:upto|up\s*to|tới|đến|từ|lương|thu\s*nhập)\s*(?:cứng|khởi\s*điểm|cơ\s*bản|lên\s*tới|hấp\s*dẫn|cạnh\s*tranh)?\s*[:\-–]?\s*\d+(?:[.,]\d+)?(?:\s*[\-–]\s*\d+(?:[.,]\d+)?)?\s*(?:triệu|tr|usd|\$|vnđ|vnd)\b"
    r"|\b\d+(?:[.,]\d+)?(?:\s*[\-–]\s*\d+(?:[.,]\d+)?)?\s*(?:triệu|tr\b|usd|\$|vnđ|vnd)"
    r"|\b\d{2,}(?:[.,]\d+)?(?:\s*[\-–]\s*\d{2,}(?:[.,]\d+)?)?\s*m\b"
    r"|\$\s*\d+(?:[.,]\d+)?"
    r")",
    flags=re.IGNORECASE,
)

VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)


def is_non_it_record(row):
    title = str(row.get("title") or "")
    if NON_IT_TITLE_RE.search(title):
        return True
    company = str(row.get("company") or "")
    if SPAM_COMPANY_RE.search(company):
        return True
    specs = row.get("specializations") or []
    if isinstance(specs, list) and specs:
        if NON_IT_SPEC_RE.search(str(specs[0])):
            return True
    loc = str(row.get("location") or "").lower()
    if "nước ngoài" in loc:
        return True
    return False


def to_million_vnd(val, currency):
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        val = val.replace(",", "").strip()
    try:
        num = float(val)
    except (ValueError, TypeError):
        return np.nan
    if num <= 0:
        return np.nan
    if currency == "USD":
        return num * USD_TO_VND_MILLION
    if currency == "VND":
        return num / 1e6
    return np.nan


def mask_salary_leakage(text):
    if not isinstance(text, str):
        return ""
    cleaned = SALARY_LEAK_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_location_group(loc_raw):
    s = str(loc_raw or "").lower()
    s_clean = re.sub(r"\(mới\)", "", s).strip()
    is_multi = int(("&" in s_clean) or ("," in s_clean) or ("nơi khác" in s_clean))
    first_place = re.split(r"[&,]", s_clean)[0].strip()

    if "hà nội" in first_place:
        city = "ha_noi"
    elif "hồ chí minh" in first_place:
        city = "ho_chi_minh"
    elif "đà nẵng" in first_place:
        city = "da_nang"
    else:
        city = "tinh_khac"
    return city, is_multi


def normalize_company_size(val):
    s = str(val or "").lower().strip()
    if not s or s == "none":
        return "unknown"
    if any(k in s for k in ["1-9", "10-24"]):
        return "small_under_25"
    if "25-99" in s:
        return "medium_25_99"
    if "100-499" in s:
        return "large_100_499"
    if any(k in s for k in ["500-1000", "1000+", "5000+"]):
        return "enterprise_500_plus"
    return "unknown"


def normalize_education(val):
    s = str(val or "").lower()
    if "đại học" in s or "thạc sĩ" in s or "tiến sĩ" in s:
        return "dai_hoc"
    if "cao đẳng" in s:
        return "cao_dang"
    if "trung cấp" in s or "sơ cấp" in s or "trung học" in s:
        return "duoi_cao_dang"
    return "unknown"


def normalize_work_mode(val):
    s = str(val or "").lower()
    if "remote" in s or "từ xa" in s or "hybrid" in s or "kết hợp" in s:
        return "hybrid_or_remote"
    if "onsite" in s or "văn phòng" in s:
        return "onsite"
    return "unknown"


def extract_seniority(title, level):
    t = str(title or "").lower()
    lv = str(level or "").lower()

    if any(k in t for k in ["thực tập", "intern", "tts", "cộng tác viên", "ctv"]) or "thực tập" in lv:
        return "intern_ctv"
    if any(k in t for k in ["fresher", "junior", "trợ lý", "assistant"]):
        return "fresher_junior"
    if (
        any(k in t for k in ["giám đốc", "director", "head of", "cto", "trưởng phòng", "phó phòng", "engineering manager", "it manager"])
        or any(k in lv for k in ["giám đốc", "trưởng phòng", "phó phòng"])
    ):
        return "manager_head"
    if any(k in t for k in ["lead", "leader", "trưởng nhóm", "principal", "architect"]) or "trưởng nhóm" in lv:
        return "lead_architect"
    if any(k in t for k in ["senior", "cao cấp", "chuyên gia"]):
        return "senior"
    if any(k in t for k in ["middle", "mid-level"]):
        return "middle"
    if ("quản lý" in lv or "giám sát" in lv) and not any(k in t for k in ["nhân viên", "chuyên viên"]):
        return "manager_head"
    return "staff_unspecified"


def extract_role_group(title, specs):
    spec_str = " ".join(specs) if isinstance(specs, list) else str(specs or "")
    text = f"{title or ''} {spec_str}".lower()

    if any(k in text for k in ["ai engineer", "ai researcher", "ứng dụng ai", "ai quantitative", "machine learning", "data scientist", "llm", "computer vision", "nlp", "mlops"]):
        return "ai_ds"
    if any(k in text for k in ["data engineer", "data analyst", "data architect", "business intelligence", "bi ", "dba", "cơ sở dữ liệu", "database", "phân tích dữ liệu", "dữ liệu"]):
        return "data"
    if any(k in text for k in ["devops", "sre", "site reliability", "cloud", "system", "network", "quản trị mạng", "kỹ sư mạng", "hạ tầng", "an ninh mạng", "an toàn thông tin", "security", "technical operations", "vận hành kỹ thuật", "quản trị hệ thống", "it teamleader", "trưởng phòng it"]):
        return "infra_devops_sec"
    if any(k in text for k in ["tester", "qc", "qa", "kiểm thử", "quality assurance", "quality control", "pqa"]):
        return "qa_tester"
    if any(k in text for k in ["business analyst", "phân tích nghiệp vụ", "product owner", "product manager", "project manager", "project management", "brse", "scrum", "erp", "sap", "ba ", "comtor", "it communicator", "it consultant", "business consultant", "presales", "giải pháp công nghệ"]):
        return "ba_pm_po"
    if any(k in text for k in ["embedded", "nhúng", "iot", "firmware", "phần cứng", "viễn thông", "điện tử"]):
        return "embedded_iot"
    if any(k in text for k in ["helpdesk", "it support", "technical support", "hỗ trợ it", "kỹ thuật it", "kỹ thuật viên", "ict"]):
        return "it_support"
    if any(k in text for k in ["game", "unity", "unreal"]):
        return "game_dev"
    if any(k in text for k in ["mobile", "ios", "android", "flutter", "react native", "swift", "kotlin"]):
        return "mobile_dev"
    if any(k in text for k in ["frontend", "front-end", "reactjs", "angular", "vue", "ui/ux"]):
        return "frontend_uiux"
    if any(k in text for k in ["fullstack", "full-stack", "backend", "back-end", "software", "developer", "lập trình", "java", ".net", "python", "php", "golang", "nodejs", "c#", "technical leader", "tech lead", "solution architect"]):
        return "backend_fullstack_swe"
    return "other_it"


def detect_language_flags(row):
    overview = " ".join(row.get("overview_requirements") or [])
    combined = f"{row.get('title') or ''} {overview} {row.get('requirements_text') or ''}".lower()
    has_en = int(bool(re.search(r"(?:tiếng anh|english|toeic|ielts)", combined)))
    has_jp = int(bool(re.search(r"(?:tiếng nhật|japanese|jlpt|\bn[123]\b)", combined)))

    jd_body = f"{row.get('description') or ''} {row.get('requirements_text') or ''}"
    vi_chars = len(VI_DIACRITIC_RE.findall(jd_body))
    is_en_jd = int(len(jd_body) >= 100 and vi_chars < 5)
    return has_en, has_jp, is_en_jd


def clean_topcv_it(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    df = pd.DataFrame(records)
    df["job_id"] = df["job_id"].astype(str)
    df = df.drop_duplicates(subset=["job_id"], keep="last").reset_index(drop=True)
    print(f"[1] Tổng job_id duy nhất: {len(df)}")



    has_ld = df["salary_min"].notna() | df["salary_max"].notna() | df["date_posted"].notna()
    has_text = (
        (df["description"].fillna("").str.strip().str.len() > 20)
        | (df["requirements_text"].fillna("").str.strip().str.len() > 20)
    )
    df = df[has_ld & has_text].copy()
    print(f"[2] Sau lọc bản ghi tải đầy đủ: {len(df)}")



    mask_non_it = df.apply(is_non_it_record, axis=1)
    df = df[~mask_non_it].copy()
    print(f"[3] Sau lọc phi IT / spam / nước ngoài: {len(df)}")



    df = df.drop_duplicates(subset=["title", "description"]).copy()
    df = df.drop_duplicates(subset=["company", "description"]).reset_index(drop=True)
    print(f"[4] Sau khử trùng lặp nội dung JD: {len(df)}")



    df["min_mil"] = [to_million_vnd(v, c) for v, c in zip(df["salary_min"], df["salary_currency"])]
    df["max_mil"] = [to_million_vnd(v, c) for v, c in zip(df["salary_max"], df["salary_currency"])]

    closed_mask = df["min_mil"].notna() & df["max_mil"].notna()
    closed_valid = closed_mask & (df["min_mil"] >= SALARY_MIN_MIL) & (df["max_mil"] <= SALARY_MAX_MIL)
    closed_mid = (df.loc[closed_valid, "min_mil"] + df.loc[closed_valid, "max_mil"]) / 2.0
    ratio_to_max = float((closed_mid / df.loc[closed_valid, "max_mil"]).median())
    ratio_to_min = float((closed_mid / df.loc[closed_valid, "min_mil"]).median())
    print(f"    Hệ số nội suy khoảng mở -> mid/max={ratio_to_max:.3f}, mid/min={ratio_to_min:.3f}")

    salary_mil = []
    range_types = []
    for lo, hi in zip(df["min_mil"], df["max_mil"]):
        if pd.notna(lo) and pd.notna(hi):
            salary_mil.append((lo + hi) / 2.0)
            range_types.append("closed")
        elif pd.notna(hi):
            salary_mil.append(hi * ratio_to_max)
            range_types.append("upper_only")
        elif pd.notna(lo):
            salary_mil.append(lo * ratio_to_min)
            range_types.append("lower_only")
        else:
            salary_mil.append(np.nan)
            range_types.append("missing")

    df["salary_mil"] = salary_mil
    df["salary_range_type"] = range_types

    outlier_mask = (
        df["salary_mil"].isna()
        | (df["salary_mil"] < SALARY_MIN_MIL)
        | (df["salary_mil"] > SALARY_MAX_MIL)
    )
    dropped_outliers = df[outlier_mask][["job_id", "title", "salary_raw", "salary_mil"]]
    if not dropped_outliers.empty:
        print(f"    Loại {len(dropped_outliers)} ca ngoài khoảng [{SALARY_MIN_MIL}, {SALARY_MAX_MIL}] triệu:")
        print(dropped_outliers.to_string(index=False))

        

    df = df[~outlier_mask].reset_index(drop=True)
    print(f"[5] Sau lọc mục tiêu salary_mil hợp lệ: {len(df)}")

    loc_parsed = df["location"].apply(parse_location_group)
    df["location_clean"] = [x[0] for x in loc_parsed]
    df["is_multi_location"] = [x[1] for x in loc_parsed]

    df["exp_years"] = pd.to_numeric(df["months_experience"], errors="coerce") / 12.0
    df["company_size_clean"] = df["company_size"].apply(normalize_company_size)
    df["education_clean"] = df["education"].apply(normalize_education)
    df["work_mode_clean"] = df["work_mode"].apply(normalize_work_mode)
    df["seniority"] = [extract_seniority(t, lv) for t, lv in zip(df["title"], df["level"])]
    df["role_group"] = [extract_role_group(t, sp) for t, sp in zip(df["title"], df["specializations"])]

    lang_flags = df.apply(detect_language_flags, axis=1)
    df["has_english_req"] = [x[0] for x in lang_flags]
    df["has_japanese_req"] = [x[1] for x in lang_flags]
    df["is_english_jd"] = [x[2] for x in lang_flags]

    df["skills_text"] = df["skills_ld"].fillna("").astype(str).str.strip()
    df["specializations_text"] = df["specializations"].apply(
        lambda x: ", ".join(x) if isinstance(x, list) else ""
    )
    df["title_clean"] = df["title"].apply(mask_salary_leakage)
    df["description_clean"] = df["description"].apply(mask_salary_leakage)
    df["requirements_clean"] = df["requirements_text"].apply(mask_salary_leakage)

    df["desc_word_count"] = df["description_clean"].str.split().str.len()
    df["req_word_count"] = df["requirements_clean"].str.split().str.len()
    df["skill_count"] = df["skills_text"].apply(
        lambda s: len([item for item in s.split(",") if item.strip()]) if s else 0
    )

    keep_cols = [
        "job_id",
        "company",
        "date_posted",
        "salary_raw",
        "salary_range_type",
        "salary_mil",
        "location_clean",
        "is_multi_location",
        "exp_years",
        "company_size_clean",
        "education_clean",
        "work_mode_clean",
        "seniority",
        "role_group",
        "has_english_req",
        "has_japanese_req",
        "is_english_jd",
        "desc_word_count",
        "req_word_count",
        "skill_count",
        "title_clean",
        "skills_text",
        "specializations_text",
        "description_clean",
        "requirements_clean",
    ]
    df_out = df[keep_cols].copy()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Đã xuất tập sạch ({len(df_out)} dòng, {df_out.shape[1]} cột) -> {output_path}")
    return df_out