from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyreadstat


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
RAW_DIR = ROOT / "Raw data"

OUT_CSV = BASE / "kyrbs2020_2024_paper_selected.csv"
OUT_SAV = BASE / "kyrbs2020_2024_paper_selected.sav"
OUT_CODEBOOK = BASE / "kyrbs2020_2024_paper_selected_variables.csv"
OUT_PREDICTORS = BASE / "kyrbs2020_2024_paper_predictor_list.csv"
OUT_LOG = BASE / "kyrbs2020_2024_paper_selection_log.md"


RAW_KEEP_CANDIDATES = [
    "OBS",
    "YEAR",
    "STRATA",
    "STRATA_NM",
    "CLUSTER",
    "W",
    "FPC",
    "CITY",
    "CTYPE",
    "CTYPE_SD",
    "SCHOOL",
    "STYPE",
    "SEX",
    "AGE",
    "AGE_M",
    "GRADE",
    "E_S_RCRD",
    "E_SES",
    "E_RES",
    "E_FM_F_1",
    "E_FM_SF_2",
    "E_FM_M_3",
    "E_FM_SM_4",
    "E_FM_GF_5",
    "E_FM_GM_6",
    "E_FM_OBS_7",
    "E_FM_YBS_8",
    "E_FM_NO_9",
    "E_EDU_F",
    "E_EDU_M",
    "PR_HT",
    "PR_BI",
    "HT",
    "WT",
    "WC_MN",
    "I_SCH_TRT",
    "V_TRT",
    "M_STR",
    "M_SAD",
    "M_LON",
    "M_SLP_EN",
    "M_SLP_HR",
    "M_SLP_MM",
    "M_WK_HR",
    "M_WK_MM",
    "M_SLP_HR_K",
    "M_SLP_MM_K",
    "M_WK_HR_K",
    "M_WK_MM_K",
    "M_SUI_CON",
    "M_SUI_PLN",
    "M_SUI_ATT",
    "INT_SPWD_TM",
    "INT_SPWK_TM",
    "AC_DAYS",
    "AC_AMNT",
    "AC_DRUNK",
    "TC_DAYS",
    "TC_AMNT",
    "TC_EC_MN",
    "TC_HTP_MN",
    "TC_SND_H",
    "TC_SND_S",
    "TC_SND_P",
    "DR_HAB",
    "DR_HAB_PUR",
    "PA_TOT",
    "PA_VIG",
    "PA_VIG_D",
    "PA_MSC",
    "PA_SWD_S",
    "PA_SWD_N",
    "PA_SWK_S",
    "PA_SWK_N",
    "F_BR",
    "F_FRUIT",
    "F_SWDRINK",
    "F_SWD_A",
    "F_FASTFOOD",
    "F_WAT",
]

FINAL_COLUMNS = [
    "OBS",
    "YEAR",
    "STRATA",
    "STRATA_NM",
    "CLUSTER",
    "W",
    "FPC",
    "sui_ideation",
    "sui_plan",
    "sui_attempt",
    "sui_any",
    "sui_stage_highest",
    "sui_pattern_inconsistent",
    "t1_ideation_or_higher_vs_none",
    "t2_plan_or_higher_given_ideation",
    "t3_attempt_given_plan",
    "M_SUI_CON",
    "M_SUI_PLN",
    "M_SUI_ATT",
    "SEX",
    "AGE",
    "AGE_M",
    "GRADE",
    "SCHOOL",
    "STYPE",
    "CTYPE",
    "CTYPE_SD",
    "CITY",
    "E_SES",
    "E_S_RCRD",
    "E_RES",
    "family_composition",
    "parental_education",
    "PR_HT",
    "PR_BI",
    "bmi",
    "adolescent_bmi_category",
    "WC_MN",
    "I_SCH_TRT",
    "V_TRT",
    "M_STR",
    "M_SAD",
    "M_LON",
    "M_SLP_EN",
    "sleep_weekday_min",
    "sleep_weekend_min",
    "sleep_daily_min",
    "smartphone_daily_min",
    "AC_DAYS",
    "AC_AMNT",
    "AC_DRUNK",
    "current_tobacco_type",
    "TC_AMNT",
    "secondhand_smoke_any",
    "drug_use_ever",
    "PA_TOT",
    "vigorous_activity_days",
    "PA_MSC",
    "sedentary_daily_min",
    "F_BR",
    "F_FRUIT",
    "sweet_drink_freq",
    "F_FASTFOOD",
    "F_WAT",
]

PREDICTORS = [
    "SEX",
    "AGE",
    "AGE_M",
    "GRADE",
    "SCHOOL",
    "STYPE",
    "CTYPE",
    "CITY",
    "E_SES",
    "E_S_RCRD",
    "E_RES",
    "family_composition",
    "parental_education",
    "PR_HT",
    "PR_BI",
    "adolescent_bmi_category",
    "WC_MN",
    "I_SCH_TRT",
    "V_TRT",
    "M_STR",
    "M_SAD",
    "M_LON",
    "M_SLP_EN",
    "sleep_daily_min",
    "smartphone_daily_min",
    "AC_DAYS",
    "AC_AMNT",
    "AC_DRUNK",
    "current_tobacco_type",
    "TC_AMNT",
    "secondhand_smoke_any",
    "drug_use_ever",
    "PA_TOT",
    "vigorous_activity_days",
    "PA_MSC",
    "sedentary_daily_min",
    "F_BR",
    "F_FRUIT",
    "sweet_drink_freq",
    "F_FASTFOOD",
    "F_WAT",
]

DERIVED_LABELS = {
    "sui_ideation": "Derived outcome: recent 12-month suicidal ideation, 1=yes, 0=no",
    "sui_plan": "Derived outcome: recent 12-month suicide plan, 1=yes, 0=no",
    "sui_attempt": "Derived outcome: recent 12-month suicide attempt, 1=yes, 0=no",
    "sui_any": "Derived outcome: any suicidal ideation, plan, or attempt, 1=yes, 0=no",
    "sui_stage_highest": "Derived outcome: highest suicidal behavior stage, 0=none, 1=ideation, 2=plan, 3=attempt",
    "sui_pattern_inconsistent": "Derived flag: hierarchy-inconsistent suicide responses, 1=yes for plan/attempt without ideation or attempt without plan",
    "t1_ideation_or_higher_vs_none": "Derived transition outcome T1: ideation vs none among hierarchy-consistent respondents, 1=yes, 0=no",
    "t2_plan_or_higher_given_ideation": "Derived transition outcome T2: plan among ideators, 1=yes, 0=no; missing outside ideation risk set",
    "t3_attempt_given_plan": "Derived transition outcome T3: attempt among planners, 1=yes, 0=no; missing outside plan risk set",
    "family_composition": "Derived predictor: family composition, 1=biological father+mother, 2=single biological parent, 3=step-parent family, 4=other",
    "parental_education": "Derived predictor: highest parental education, 1=middle school or lower, 2=high school, 3=college or higher, 4=unknown only",
    "bmi": "Derived predictor: body mass index from self-reported height and weight",
    "adolescent_bmi_category": "Derived predictor: WHO 2007 BMI-for-age category, 1=thinness/severe thinness (<-2SD), 2=normal (-2SD to +1SD), 3=overweight (>+1SD to +2SD), 4=obesity (>+2SD)",
    "sleep_weekday_min": "Derived predictor: weekday sleep duration in minutes",
    "sleep_weekend_min": "Derived predictor: weekend sleep duration in minutes",
    "sleep_daily_min": "Derived predictor: weighted daily sleep minutes, (weekday*5 + weekend*2)/7",
    "smartphone_daily_min": "Derived predictor: weighted daily smartphone use minutes, (INT_SPWD_TM*5 + INT_SPWK_TM*2)/7",
    "current_tobacco_type": "Derived predictor: current tobacco-product use, 0=none, 1=cigarette only, 2=e-cig/HTP only, 3=both",
    "secondhand_smoke_any": "Derived predictor: any recent secondhand smoke exposure at home, school, or public indoor place",
    "drug_use_ever": "Harmonized predictor: lifetime habitual/intentional drug use, 1=no, 2=yes",
    "vigorous_activity_days": "Harmonized predictor: recent 7-day vigorous physical activity days",
    "sedentary_daily_min": "Derived predictor: weighted daily sedentary minutes, study plus non-study sitting time",
    "sweet_drink_freq": "Harmonized predictor: recent 7-day sugar-sweetened drink frequency",
}


def num(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[col], errors="coerce")


def read_who_bmi_reference(path: Path) -> pd.DataFrame:
    """Read the compact WHO 2007 BMI-for-age Excel table without an Excel dependency."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("x:si", ns):
                shared_strings.append("".join(text.text or "" for text in item.findall(".//x:t", ns)))

        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows: list[list[str]] = []
        for row in sheet.findall(".//x:sheetData/x:row", ns):
            values: list[str] = []
            for cell in row.findall("x:c", ns):
                value = cell.find("x:v", ns)
                text = "" if value is None else value.text or ""
                if cell.attrib.get("t") == "s" and text:
                    text = shared_strings[int(text)]
                values.append(text)
            rows.append(values)

    header = rows[0]
    table = pd.DataFrame(rows[1:], columns=header)
    for col in table.columns:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table


def derive_adolescent_bmi_category(df: pd.DataFrame, bmi: pd.Series) -> pd.Series:
    boys = read_who_bmi_reference(BASE / "bmi-boys-z-who-2007-exp.xlsx")
    girls = read_who_bmi_reference(BASE / "bmi-girls-z-who-2007-exp.xlsx")

    refs = pd.concat(
        [
            boys.assign(SEX=1),
            girls.assign(SEX=2),
        ],
        ignore_index=True,
    )[["SEX", "Month", "SD2neg", "SD1", "SD2"]].rename(columns={"Month": "AGE_M_round"})

    work = pd.DataFrame(
        {
            "SEX": num(df, "SEX"),
            "AGE_M_round": num(df, "AGE_M").round(),
            "bmi": bmi,
        },
        index=df.index,
    )
    work = work.merge(refs, how="left", on=["SEX", "AGE_M_round"], sort=False)

    category = pd.Series(np.nan, index=df.index, dtype="float")
    valid = work[["bmi", "SD2neg", "SD1", "SD2"]].notna().all(axis=1)
    category.loc[valid & work["bmi"].lt(work["SD2neg"])] = 1
    category.loc[valid & work["bmi"].ge(work["SD2neg"]) & work["bmi"].le(work["SD1"])] = 2
    category.loc[valid & work["bmi"].gt(work["SD1"]) & work["bmi"].le(work["SD2"])] = 3
    category.loc[valid & work["bmi"].gt(work["SD2"])] = 4
    return category.astype("Int64")


def yes_no_from_two(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index)
    out[series.eq(1)] = 0
    out[series.eq(2)] = 1
    return out


def sleep_duration(bed_h: pd.Series, bed_m: pd.Series, wake_h: pd.Series, wake_m: pd.Series) -> pd.Series:
    start = bed_h * 60 + bed_m
    end = wake_h * 60 + wake_m
    duration = end - start
    duration = duration.where(duration > 0, duration + 24 * 60)
    return duration.where(duration.between(0, 24 * 60))


def derive_family_composition(df: pd.DataFrame) -> pd.Series:
    father = num(df, "E_FM_F_1").eq(1)
    step_father = num(df, "E_FM_SF_2").eq(2)
    mother = num(df, "E_FM_M_3").eq(3)
    step_mother = num(df, "E_FM_SM_4").eq(4)

    out = pd.Series(4, index=df.index, dtype="Int64")
    out[step_father | step_mother] = 3
    out[father & mother & ~step_father & ~step_mother] = 1
    out[(father ^ mother) & ~step_father & ~step_mother] = 2
    return out


def derive_parental_education(df: pd.DataFrame) -> pd.Series:
    father = num(df, "E_EDU_F")
    mother = num(df, "E_EDU_M")
    known = pd.concat([father.where(father.between(1, 3)), mother.where(mother.between(1, 3))], axis=1)
    highest = known.max(axis=1, skipna=True)
    out = highest.astype("Float64")
    unknown_only = highest.isna() & (father.eq(4) | mother.eq(4))
    out[unknown_only] = 4
    return out.astype("Int64")


def derive_current_tobacco_type(df: pd.DataFrame) -> pd.Series:
    cigarette_current = num(df, "TC_DAYS").between(2, 7)
    ecig_current = num(df, "TC_EC_MN").eq(2) | num(df, "TC_HTP_MN").eq(2)
    out = pd.Series(0, index=df.index, dtype="Int64")
    out[cigarette_current & ~ecig_current] = 1
    out[~cigarette_current & ecig_current] = 2
    out[cigarette_current & ecig_current] = 3
    return out


def derive_secondhand_smoke_any(df: pd.DataFrame) -> pd.Series:
    parts = [num(df, col).between(2, 8) for col in ["TC_SND_H", "TC_SND_S", "TC_SND_P"] if col in df]
    if not parts:
        return pd.Series(np.nan, index=df.index)
    return pd.concat(parts, axis=1).any(axis=1).astype("Int64")


def add_derived_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sui_ideation"] = yes_no_from_two(num(out, "M_SUI_CON"))
    out["sui_plan"] = yes_no_from_two(num(out, "M_SUI_PLN"))
    out["sui_attempt"] = yes_no_from_two(num(out, "M_SUI_ATT"))
    out["sui_any"] = pd.concat([out["sui_ideation"], out["sui_plan"], out["sui_attempt"]], axis=1).max(axis=1)
    out["sui_stage_highest"] = 0
    out.loc[out["sui_ideation"].eq(1), "sui_stage_highest"] = 1
    out.loc[out["sui_plan"].eq(1), "sui_stage_highest"] = 2
    out.loc[out["sui_attempt"].eq(1), "sui_stage_highest"] = 3
    out.loc[out["sui_any"].isna(), "sui_stage_highest"] = np.nan
    out["sui_pattern_inconsistent"] = (
        ((out["sui_plan"].eq(1) | out["sui_attempt"].eq(1)) & out["sui_ideation"].eq(0))
        | (out["sui_attempt"].eq(1) & out["sui_plan"].eq(0))
    ).astype("Int64")
    out["t1_ideation_or_higher_vs_none"] = out["sui_ideation"]
    out.loc[out["sui_pattern_inconsistent"].eq(1), "t1_ideation_or_higher_vs_none"] = np.nan
    out["t2_plan_or_higher_given_ideation"] = np.nan
    ideation_risk_set = out["sui_ideation"].eq(1) & out["sui_pattern_inconsistent"].eq(0)
    out.loc[ideation_risk_set, "t2_plan_or_higher_given_ideation"] = out.loc[ideation_risk_set, "sui_plan"]
    out["t3_attempt_given_plan"] = np.nan
    plan_risk_set = out["sui_plan"].eq(1) & out["sui_pattern_inconsistent"].eq(0)
    out.loc[plan_risk_set, "t3_attempt_given_plan"] = out.loc[plan_risk_set, "sui_attempt"]

    out["family_composition"] = derive_family_composition(out)
    out["parental_education"] = derive_parental_education(out)
    out["bmi"] = num(out, "WT") / (num(out, "HT") / 100) ** 2
    out["bmi"] = out["bmi"].where(out["bmi"].between(10, 60))
    out["adolescent_bmi_category"] = derive_adolescent_bmi_category(out, out["bmi"])

    out["sleep_weekday_min"] = sleep_duration(
        num(out, "M_SLP_HR"), num(out, "M_SLP_MM"), num(out, "M_WK_HR"), num(out, "M_WK_MM")
    )
    out["sleep_weekend_min"] = sleep_duration(
        num(out, "M_SLP_HR_K"), num(out, "M_SLP_MM_K"), num(out, "M_WK_HR_K"), num(out, "M_WK_MM_K")
    )
    out["sleep_daily_min"] = (out["sleep_weekday_min"] * 5 + out["sleep_weekend_min"] * 2) / 7
    out["smartphone_daily_min"] = (num(out, "INT_SPWD_TM") * 5 + num(out, "INT_SPWK_TM") * 2) / 7

    weekday_sedentary = num(out, "PA_SWD_S") + num(out, "PA_SWD_N")
    weekend_sedentary = num(out, "PA_SWK_S") + num(out, "PA_SWK_N")
    out["sedentary_daily_min"] = (weekday_sedentary * 5 + weekend_sedentary * 2) / 7

    out["current_tobacco_type"] = derive_current_tobacco_type(out)
    out["secondhand_smoke_any"] = derive_secondhand_smoke_any(out)
    out["drug_use_ever"] = num(out, "DR_HAB_PUR").combine_first(num(out, "DR_HAB"))
    out["vigorous_activity_days"] = num(out, "PA_VIG_D").combine_first(num(out, "PA_VIG"))
    out["sweet_drink_freq"] = num(out, "F_SWD_A").combine_first(num(out, "F_SWDRINK"))
    return out


def missing_summary(series: pd.Series) -> str:
    missing = int(series.isna().sum())
    return f"{missing / len(series) * 100:.2f}% ({missing:,})"


def value_summary(series: pd.Series) -> str:
    nonmissing = series.dropna()
    if nonmissing.empty:
        return "all missing"
    unique_count = nonmissing.nunique()
    if pd.api.types.is_numeric_dtype(nonmissing) and unique_count > 12:
        return f"continuous/range {nonmissing.min():.2f}-{nonmissing.max():.2f}; median {nonmissing.median():.2f}"
    if unique_count > 20:
        counts = nonmissing.value_counts().head(10)
        top = "; ".join(f"{k}={int(v):,}" for k, v in counts.items())
        return f"{unique_count:,} unique values; top values: {top}"
    counts = nonmissing.value_counts().sort_index()
    return "; ".join(f"{k}={int(v):,}" for k, v in counts.items())


def build_codebook(df: pd.DataFrame, raw_labels: dict[str, str]) -> pd.DataFrame:
    role = {}
    for col in FINAL_COLUMNS:
        role[col] = "predictor"
    for col in ["OBS", "YEAR"]:
        role[col] = "id_year"
    for col in ["STRATA", "STRATA_NM", "CLUSTER", "W", "FPC"]:
        role[col] = "survey_design"
    for col in [
        "sui_ideation",
        "sui_plan",
        "sui_attempt",
        "sui_any",
        "sui_stage_highest",
        "sui_pattern_inconsistent",
        "t1_ideation_or_higher_vs_none",
        "t2_plan_or_higher_given_ideation",
        "t3_attempt_given_plan",
        "M_SUI_CON",
        "M_SUI_PLN",
        "M_SUI_ATT",
    ]:
        role[col] = "outcome"

    rows = []
    for col in FINAL_COLUMNS:
        rows.append(
            {
                "variable": col,
                "role": role[col],
                "label": DERIVED_LABELS.get(col, raw_labels.get(col, "")),
                "missing": missing_summary(df[col]),
                "values": value_summary(df[col]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    frames = []
    raw_labels: dict[str, str] = {}
    input_shapes = []

    for path in sorted(RAW_DIR.glob("kyrbs202[0-4].sav")):
        _, raw_meta = pyreadstat.read_sav(str(path), metadataonly=True)
        available = [col for col in RAW_KEEP_CANDIDATES if col in raw_meta.column_names]
        frame, meta = pyreadstat.read_sav(str(path), usecols=available, apply_value_formats=False)
        year = int(path.stem[-4:])
        frame["YEAR"] = frame["YEAR"].fillna(year) if "YEAR" in frame else year
        frames.append(frame)
        input_shapes.append((year, raw_meta.number_rows, raw_meta.number_columns, len(available)))
        raw_labels.update({name: label for name, label in zip(meta.column_names, meta.column_labels or []) if label})

    pooled = pd.concat(frames, ignore_index=True, sort=False)
    pooled = add_derived_variables(pooled)
    selected = pooled[FINAL_COLUMNS].copy()

    selected.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    pyreadstat.write_sav(selected, str(OUT_SAV), column_labels={col: DERIVED_LABELS.get(col, raw_labels.get(col, "")) for col in selected.columns})

    codebook = build_codebook(selected, raw_labels)
    codebook.to_csv(OUT_CODEBOOK, index=False, encoding="utf-8-sig")
    pd.DataFrame({"predictor": PREDICTORS}).to_csv(OUT_PREDICTORS, index=False, encoding="utf-8-sig")

    stage_counts = selected["sui_stage_highest"].value_counts(dropna=False).sort_index()
    with OUT_LOG.open("w", encoding="utf-8") as f:
        f.write("# KYRBS 2020-2024 Paper Variable Selection Log\n\n")
        f.write("Original raw `.sav` files were not modified. This script created a new pooled paper-ready dataset.\n\n")
        f.write("## Inputs\n\n")
        f.write("| Year | Raw rows | Raw columns | Raw columns read |\n")
        f.write("|---|---:|---:|---:|\n")
        for year, rows, cols, read_cols in input_shapes:
            f.write(f"| {year} | {rows:,} | {cols:,} | {read_cols:,} |\n")
        f.write("\n## Output\n\n")
        f.write(f"- Rows: {len(selected):,}\n")
        f.write(f"- Columns kept in final dataset: {selected.shape[1]:,}\n")
        f.write(f"- Predictor columns: {len(PREDICTORS):,}\n")
        f.write(f"- Output CSV: `{OUT_CSV.name}`\n")
        f.write(f"- Output SAV: `{OUT_SAV.name}`\n")
        f.write(f"- Variable codebook: `{OUT_CODEBOOK.name}`\n")
        f.write(f"- Predictor list: `{OUT_PREDICTORS.name}`\n\n")
        f.write("## Highest Suicidal Behavior Stage Counts\n\n")
        f.write("| Stage | Meaning | N |\n")
        f.write("|---:|---|---:|\n")
        meanings = {0.0: "none", 1.0: "ideation only/highest", 2.0: "plan highest", 3.0: "attempt highest"}
        for stage, count in stage_counts.items():
            f.write(f"| {stage} | {meanings.get(stage, 'missing')} | {count:,} |\n")
        f.write("\n## Stage-wise Transition Outcome Counts\n\n")
        f.write("| Outcome | Non-missing N | Positive N |\n")
        f.write("|---|---:|---:|\n")
        for col in [
            "t1_ideation_or_higher_vs_none",
            "t2_plan_or_higher_given_ideation",
            "t3_attempt_given_plan",
        ]:
            nonmissing = int(selected[col].notna().sum())
            positive = int(selected[col].eq(1).sum())
            f.write(f"| `{col}` | {nonmissing:,} | {positive:,} |\n")
        f.write("\n## Selection Rule\n\n")
        f.write(
            "Kept survey design variables, staged suicide outcomes, core sociodemographic variables, "
            "and predictors aligned with the manuscript protocol: mental health, sleep, alcohol, tobacco, "
            "drug use, physical activity/sedentary behavior, diet, injury, and body/health perception. "
            "Year-specific raw variables were removed after harmonized derived variables were created.\n"
        )
        f.write(
            "\n## BMI Derivation\n\n"
            "- Continuous `bmi` was calculated as `WT / (HT / 100) ** 2` and retained only when BMI was between 10 and 60.\n"
            "- Machine-learning predictor `adolescent_bmi_category` was derived from `bmi`, `AGE_M`, and `SEX` using WHO 2007 BMI-for-age 5-19 years cutoffs.\n"
            "- Coding: 1=thinness/severe thinness (<-2SD), 2=normal (-2SD to +1SD), 3=overweight (>+1SD to +2SD), 4=obesity (>+2SD).\n"
        )

    print(f"Saved {OUT_CSV} with {selected.shape[0]:,} rows and {selected.shape[1]:,} columns")
    print(f"Saved {OUT_SAV}")
    print(f"Saved {OUT_CODEBOOK}")
    print(f"Saved {OUT_PREDICTORS}")
    print(f"Saved {OUT_LOG}")


if __name__ == "__main__":
    main()
