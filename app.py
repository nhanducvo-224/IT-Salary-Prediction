import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import src.model_utils 

app = Flask(__name__)

MODEL_PATH = Path("models/ridge_hybrid_salary.joblib")
model = joblib.load(MODEL_PATH)

VN_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)
JP_RE = re.compile(
    r"(?:tiếng nhật|japanese|\bn1\b|\bn2\b|\bn3\b|\bjlpt\b|\bbrse\b)",
    flags=re.IGNORECASE,
)

OPTIONS = {
    "role_group": [
        ("backend_fullstack_swe", "Backend / Fullstack / Software Engineer"),
        ("frontend_uiux", "Frontend / UI-UX"),
        ("mobile_dev", "Mobile Developer (iOS / Android / Flutter)"),
        ("ai_ds", "AI / Machine Learning / Data Science"),
        ("data", "Data Engineer / Data Analyst / BI"),
        ("infra_devops_sec", "DevOps / Cloud / Hạ tầng / Security"),
        ("ba_pm_po", "Business Analyst / PM / Product Owner"),
        ("qa_tester", "QA / Tester / QC"),
        ("game_dev", "Game Developer (Unity / Unreal)"),
        ("embedded_iot", "Embedded / IoT / Firmware"),
        ("it_support", "IT Support / Helpdesk / Quản trị mạng"),
        ("other_it", "Vị trí IT khác"),
    ],
    "seniority": [
        ("intern_ctv", "Thực tập sinh / Cộng tác viên"),
        ("fresher_junior", "Fresher / Junior"),
        ("staff_unspecified", "Nhân viên (không ghi rõ cấp bậc)"),
        ("middle", "Middle"),
        ("senior", "Senior"),
        ("lead_architect", "Team Lead / Tech Lead / Architect"),
        ("manager_head", "Manager / Trưởng phòng / Giám đốc"),
    ],
    "location_clean": [
        ("ha_noi", "Hà Nội"),
        ("ho_chi_minh", "TP. Hồ Chí Minh"),
        ("da_nang", "Đà Nẵng"),
        ("tinh_khac", "Tỉnh / Thành phố khác"),
    ],
    "company_size_clean": [
        ("small_under_25", "Dưới 25 nhân sự"),
        ("medium_25_99", "25 - 99 nhân sự"),
        ("large_100_499", "100 - 499 nhân sự"),
        ("enterprise_500_plus", "Trên 500 nhân sự (Enterprise)"),
        ("unknown", "Không công khai / Không rõ"),
    ],
    "education_clean": [
        ("dai_hoc", "Đại học trở lên"),
        ("cao_dang", "Cao đẳng"),
        ("duoi_cao_dang", "Dưới Cao đẳng / Trung cấp"),
        ("unknown", "Không yêu cầu bằng cấp cụ thể"),
    ],
    "work_mode_clean": [
        ("onsite", "Onsite (Tại văn phòng)"),
        ("hybrid_or_remote", "Hybrid / Remote (Linh hoạt)"),
    ],
}

LABEL_LOOKUP = {
    col: dict(items) for col, items in OPTIONS.items()
}

PRESETS = {
    "ai_fresher": {
        "title": "AI / NLP Engineer (Fresher - Junior)",
        "exp_years": "1",
        "role_group": "ai_ds",
        "seniority": "fresher_junior",
        "location_clean": "da_nang",
        "company_size_clean": "large_100_499",
        "education_clean": "dai_hoc",
        "work_mode_clean": "onsite",
        "is_multi_location": False,
        "skills": "Python, PyTorch, Hugging Face, NLP, RAG, SQL, Docker",
        "description": "Tham gia xây dựng, huấn luyện và tinh chỉnh các mô hình xử lý ngôn ngữ tự nhiên tiếng Việt, triển khai hệ thống chatbot RAG và tích hợp REST API với đội ngũ Backend.",
        "requirements": "Tốt nghiệp đại học chuyên ngành CNTT, Khoa học máy tính hoặc Trí tuệ nhân tạo. Thành thạo Python, có kiến thức nền tảng vững về Machine Learning, Deep Learning và sử dụng được Git, Docker.",
    },
    "devops_senior": {
        "title": "Senior DevOps / Cloud Engineer (AWS & Kubernetes)",
        "exp_years": "4",
        "role_group": "infra_devops_sec",
        "seniority": "senior",
        "location_clean": "ha_noi",
        "company_size_clean": "enterprise_500_plus",
        "education_clean": "dai_hoc",
        "work_mode_clean": "hybrid_or_remote",
        "is_multi_location": True,
        "skills": "AWS, Kubernetes, Docker, CI/CD, Terraform, Security, Microservices",
        "description": "Design, build and operate scalable cloud infrastructure on AWS for high-traffic fintech products. Manage Kubernetes clusters, automate CI/CD pipelines, monitor system reliability and enforce cloud security standards across engineering teams.",
        "requirements": "At least 4 years of hands-on experience in DevOps or Cloud Engineering. Deep expertise in AWS, Docker, Kubernetes, microservices architecture, infrastructure as code and production security best practices.",
    },
    "brse_jp": {
        "title": "Bridge Software Engineer (BrSE Tiếng Nhật N2 - Java)",
        "exp_years": "3",
        "role_group": "backend_fullstack_swe",
        "seniority": "lead_architect",
        "location_clean": "ha_noi",
        "company_size_clean": "enterprise_500_plus",
        "education_clean": "dai_hoc",
        "work_mode_clean": "hybrid_or_remote",
        "is_multi_location": False,
        "skills": "Java, Spring Boot, SQL, Tiếng Nhật N2, BrSE, Agile, Scrum",
        "description": "Làm cầu nối kỹ thuật trực tiếp giữa khách hàng Nhật Bản và đội ngũ phát triển tại Việt Nam. Phân tích yêu cầu nghiệp vụ, thiết kế hệ thống backend Java, quản lý tiến độ dự án theo quy trình Agile Scrum và đảm bảo chất lượng sản phẩm.",
        "requirements": "Có từ 3 năm kinh nghiệm phát triển phần mềm bằng Java hoặc vị trí tương đương. Trình độ tiếng Nhật từ N2 trở lên, giao tiếp tốt với khách hàng Nhật, hiểu rõ quy trình phát triển phần mềm và kiến trúc hệ thống.",
    },
}


def format_feature_name(raw_name: str) -> str:
    if raw_name == "num__exp_years":
        return "Số năm kinh nghiệm"
    if raw_name == "num__desc_word_count":
        return "Độ chi tiết phần Mô tả công việc"
    if raw_name == "num__req_word_count":
        return "Độ chi tiết phần Yêu cầu ứng viên"
    if raw_name == "flags__has_japanese_req":
        return "Có yêu cầu tiếng Nhật (N1-N3 / BrSE)"
    if raw_name == "flags__is_english_jd":
        return "JD viết hoàn toàn bằng tiếng Anh"
    if raw_name == "flags__is_multi_location":
        return "Tuyển dụng tại nhiều tỉnh/thành phố"

    if raw_name.startswith("tfidf_short__"):
        token = raw_name.replace("tfidf_short__", "", 1)
        return f"Từ khóa Tiêu đề/Kỹ năng: “{token}”"
    if raw_name.startswith("tfidf_body__"):
        token = raw_name.replace("tfidf_body__", "", 1)
        return f"Từ khóa nội dung JD: “{token}”"

    if raw_name.startswith("cat__"):
        body = raw_name.replace("cat__", "", 1)
        prefixes = [
            ("role_group_", "Nhóm vị trí", "role_group"),
            ("seniority_", "Cấp bậc", "seniority"),
            ("location_clean_", "Địa điểm", "location_clean"),
            ("company_size_clean_", "Quy mô công ty", "company_size_clean"),
            ("education_clean_", "Học vấn", "education_clean"),
            ("work_mode_clean_", "Hình thức làm việc", "work_mode_clean"),
        ]
        for prefix, vn_col, key in prefixes:
            if body.startswith(prefix):
                val = body.replace(prefix, "", 1)
                pretty_val = LABEL_LOOKUP[key].get(val, val)
                return f"{vn_col}: {pretty_val}"

    return raw_name


def run_prediction(form_data: dict) -> dict:
    title = form_data["title"].strip()
    skills = form_data["skills"].strip()
    desc = form_data["description"].strip()
    req = form_data["requirements"].strip()

    exp_raw = form_data["exp_years"].strip()
    if exp_raw == "":
        exp_years = np.nan
    else:
        exp_years = float(np.clip(float(exp_raw), 0.0, 20.0))

    full_raw = f"{title} {skills} {desc} {req}".strip()
    vn_chars = len(VN_DIACRITIC_RE.findall(full_raw))
    is_eng = int(len(full_raw) >= 40 and (vn_chars / max(len(full_raw), 1)) < 0.01)
    has_jp = int(bool(JP_RE.search(full_raw)))

    row = pd.DataFrame([{
        "exp_years": exp_years,
        "desc_word_count": len(desc.split()),
        "req_word_count": len(req.split()),
        "is_multi_location": int(form_data["is_multi_location"]),
        "has_japanese_req": has_jp,
        "is_english_jd": is_eng,
        "location_clean": form_data["location_clean"],
        "company_size_clean": form_data["company_size_clean"],
        "education_clean": form_data["education_clean"],
        "work_mode_clean": form_data["work_mode_clean"],
        "seniority": form_data["seniority"],
        "role_group": form_data["role_group"],
        "short_text": f"{title} {skills}".strip(),
        "body_text": f"{desc} {req}".strip(),
    }])

    raw_pred = float(model.predict(row)[0])
    pred = float(np.clip(raw_pred, 1.5, 100.0))

    margin = 2.5 if pred < 10 else (4.2 if pred < 25 else (5.5 if pred < 40 else 10.0))
    low = max(1.5, pred - margin)
    high = min(100.0, pred + margin)

    pipe = model.regressor_
    x_imp = pipe.named_steps["exp_impute"].transform(row)
    x_vec = pipe.named_steps["prep"].transform(x_imp)[0]
    ridge = pipe.named_steps["model"]
    feat_names = pipe.named_steps["prep"].get_feature_names_out()

    contrib = x_vec * ridge.coef_
    contrib_df = pd.DataFrame({"feature": feat_names, "impact": contrib})
    contrib_df = contrib_df[contrib_df["impact"].abs() > 1e-3]

    top_pos_df = contrib_df[contrib_df["impact"] > 0].nlargest(6, "impact")
    top_neg_df = contrib_df[contrib_df["impact"] < 0].nsmallest(6, "impact")

    max_abs = max(
        float(top_pos_df["impact"].abs().max()) if not top_pos_df.empty else 0.0,
        float(top_neg_df["impact"].abs().max()) if not top_neg_df.empty else 0.0,
        0.01,
    )

    def build_items(df_part):
        items = []
        for _, r in df_part.iterrows():
            val = float(r["impact"])
            items.append({
                "label": format_feature_name(r["feature"]),
                "impact": round(val, 3),
                "bar_pct": min(100, round(abs(val) / max_abs * 100, 1)),
            })
        return items

    return {
        "pred": round(pred, 1),
        "low": round(low, 1),
        "high": round(high, 1),
        "usd_approx": round(pred * 1_000_000 / 25_400),
        "is_english_jd": bool(is_eng),
        "has_japanese_req": bool(has_jp),
        "desc_words": len(desc.split()),
        "req_words": len(req.split()),
        "top_pos": build_items(top_pos_df),
        "top_neg": build_items(top_neg_df),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    form_data = dict(PRESETS["ai_fresher"])
    result = None
    error_msg = None

    if request.method == "POST":
        form_data = {
            "title": request.form.get("title", ""),
            "exp_years": request.form.get("exp_years", ""),
            "role_group": request.form.get("role_group", "backend_fullstack_swe"),
            "seniority": request.form.get("seniority", "staff_unspecified"),
            "location_clean": request.form.get("location_clean", "ha_noi"),
            "company_size_clean": request.form.get("company_size_clean", "large_100_499"),
            "education_clean": request.form.get("education_clean", "dai_hoc"),
            "work_mode_clean": request.form.get("work_mode_clean", "onsite"),
            "is_multi_location": request.form.get("is_multi_location") == "on",
            "skills": request.form.get("skills", ""),
            "description": request.form.get("description", ""),
            "requirements": request.form.get("requirements", ""),
        }
        try:
            if not form_data["title"].strip():
                raise ValueError("Vui lòng nhập tiêu đề công việc (Job Title).")
            result = run_prediction(form_data)
        except Exception as exc:
            error_msg = f"Không thể dự đoán: {exc}"

    return render_template(
        "index.html",
        options=OPTIONS,
        presets=PRESETS,
        form_data=form_data,
        result=result,
        error_msg=error_msg,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)