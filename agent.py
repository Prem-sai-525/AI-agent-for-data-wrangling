from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from utils import execute_wrangling
import pandas as pd
import numpy as np
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import time

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
referer_url = os.getenv("RENDER_EXTERNAL_URL", "http://localhost:3000")

llm = ChatOpenAI(
    model="deepseek/deepseek-chat",
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    default_headers={
        "HTTP-Referer": referer_url,
        "X-Title": "Data Wrangler Agent",
    },
    max_retries=2,
    timeout=120,
    max_tokens=2048
)

class AgentState(TypedDict):
    file_path: str
    code: Optional[str]
    error: Optional[str]
    summary: List[str]
    output_path: Optional[str]
    iteration: int
    analysis: Optional[str]
    data_profile: Optional[str]


def build_data_profile(df: pd.DataFrame) -> str:
    """
    Builds a rich, generic profile of ANY dataframe.
    No column names are hardcoded — everything is discovered dynamically.
    """
    lines = []
    lines.append(f"SHAPE: {df.shape[0]} rows x {df.shape[1]} columns\n")

    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        null_count = series.isnull().sum()
        null_pct = round(null_count / len(df) * 100, 1)
        unique_count = series.nunique()
        samples = series.dropna().head(5).tolist()

        # Detect already-valid ISO dates (YYYY-MM-DD)
        looks_iso_date = False
        if dtype == object:
            iso_match = series.dropna().str.match(r'^\d{4}-\d{2}-\d{2}$')
            looks_iso_date = iso_match.mean() > 0.95 if len(iso_match) > 0 else False

        # Detect likely NUMERIC disguised as string 
        looks_numeric = False
        if dtype == object and not looks_iso_date:
            test = series.dropna().str.replace(r'[^\d.\-]', '', regex=True)
            numeric_ratio = pd.to_numeric(test, errors='coerce').notna().mean()
            looks_numeric = numeric_ratio > 0.7

        #  Detect likely DATE disguised as string (non-ISO)
        looks_date = False
        if dtype == object and not looks_numeric and not looks_iso_date:
            try:
                parsed = pd.to_datetime(series.dropna().head(20), errors='coerce')
                looks_date = parsed.notna().mean() > 0.7
            except Exception:
                looks_date = False

        # Detect HIGH CARDINALITY vs CATEGORICAL 
        is_categorical = (
            dtype == object
            and not looks_numeric
            and not looks_date
            and not looks_iso_date
            and unique_count <= 30
        )

        uniqueness_ratio = unique_count / max(len(df), 1)
        is_identifier = dtype == object and uniqueness_ratio > 0.7 and not looks_numeric

        dup_count = series.duplicated().sum()

        line = (
            f"Column: '{col}'\n"
            f"  dtype         : {dtype}\n"
            f"  nulls         : {null_count} ({null_pct}%)\n"
            f"  unique values : {unique_count}\n"
            f"  uniqueness ratio: {round(uniqueness_ratio, 2)}\n"
            f"  duplicates    : {dup_count}\n"
            f"  sample values : {samples}\n"
            f"  DETECTED AS   : "
        )

        if looks_iso_date:
            line += f"ALREADY VALID ISO DATE — DO NOT RE-PARSE\n"
        elif looks_numeric:
            noise = series.dropna().str.replace(r'[\d.\-\s]', '', regex=True)
            noise_chars = noise[noise != ''].unique().tolist()[:5]
            line += f"DISGUISED NUMERIC (noise chars found: {noise_chars})\n"
        elif looks_date:
            line += f"DISGUISED DATE (mixed formats likely)\n"
        elif is_identifier:
            line += f"IDENTIFIER / HIGH-CARDINALITY TEXT — DO NOT FFILL\n"
        elif is_categorical:
            if dtype == object:
                casing_variants = series.dropna().str.strip().unique().tolist()[:8]
                line += f"CATEGORICAL (variants: {casing_variants})\n"
            else:
                line += f"CATEGORICAL\n"
        else:
            line += f"TEXT / HIGH-CARDINALITY\n"

        lines.append(line)

    total_dups = df.duplicated().sum()
    lines.append(f"\nWHOLE-ROW DUPLICATES: {total_dups}")

    all_null_rows = df.isnull().all(axis=1).sum()
    lines.append(f"ALL-NULL ROWS: {all_null_rows}")

    # ── Flag rows missing identifier column values ─────────────────────
    for col in df.columns:
        series = df[col]
        uniqueness_ratio = series.nunique() / max(len(df), 1)
        is_identifier = series.dtype == object and uniqueness_ratio > 0.7
        if is_identifier:
            missing_id_rows = series.isnull().sum()
            if missing_id_rows > 0:
                lines.append(
                    f"\nWARNING: Column '{col}' appears to be an IDENTIFIER "
                    f"but has {missing_id_rows} null rows — these rows should be DROPPED."
                )

    return "\n".join(lines)


def analyzer_node(state: AgentState):
    df = pd.read_csv(state['file_path'])
    data_profile = build_data_profile(df)

    prompt = f"""
    You are a Data Architect. Below is an AUTO-GENERATED profile of an UNKNOWN dataset.
    You do NOT know the domain or column meanings in advance.

    DATA PROFILE:
    {data_profile}

    Your job:
    1. For each column marked DISGUISED NUMERIC — explain what noise needs stripping.
    2. For each column marked DISGUISED DATE — explain what format standardization is needed.
    3. For each column marked ALREADY VALID ISO DATE — confirm NO re-parsing is needed, only type-cast with pd.to_datetime.
    4. For columns with high null% — recommend imputation strategy:
       - NUMERIC → median
       - CATEGORICAL → mode
       - IDENTIFIER / HIGH-CARDINALITY TEXT → DROP those rows (do NOT fill)
       - DATE → ffill/bfill only (never fill date with mode or median)
    5. For CATEGORICAL columns — flag casing/whitespace inconsistencies.
    6. Flag whole-row duplicates and all-null rows for removal.
    7. Flag rows where IDENTIFIER columns (high uniqueness ratio) are null — recommend dropping them.

    Be specific to the COLUMN NAMES and SAMPLE VALUES you see above.
    Do NOT invent column names not present in the profile.
    """

    for attempt in range(3):
        try:
            response = llm.invoke(prompt)
            return {
                "analysis": response.content,
                "data_profile": data_profile,
                "iteration": 0
            }
        except Exception as e:
            if "504" in str(e) and attempt < 2:
                print(f"⚠️ API Timeout. Retrying... (Attempt {attempt+1})")
                time.sleep(2)
                continue
            raise e


def programmer_node(state: AgentState):
    df = pd.read_csv(state['file_path'])
    df_sample = df.head(8).to_string()

    prompt = f"""
    You are a Senior Data Engineer. Write a Python script to clean the variable `df`.

    The script must be based ONLY on what you observe below.
    Do NOT invent column names. Do NOT assume domain knowledge.

    ══════════════════════════════════════════
    ACTUAL DATA SAMPLE (first 8 rows):
    {df_sample}

    ══════════════════════════════════════════
    AUTO-DETECTED DATA PROFILE:
    {state['data_profile']}

    ══════════════════════════════════════════
    DATA ARCHITECT ANALYSIS:
    {state['analysis']}

    ══════════════════════════════════════════
    UNIVERSAL CLEANING RULES — READ EVERY RULE BEFORE WRITING ANY CODE:

    ─────────────────────────────────────────
    RULE 0 — CLASSIFY COLUMNS FIRST (do this mentally before touching any column)
    ─────────────────────────────────────────
    Classify every column into EXACTLY ONE of these types based on the DATA PROFILE:
      A. ALREADY VALID ISO DATE      → e.g. "ALREADY VALID ISO DATE — DO NOT RE-PARSE"
      B. DISGUISED DATE              → e.g. "DISGUISED DATE"
      C. DISGUISED NUMERIC           → e.g. "DISGUISED NUMERIC"
      D. IDENTIFIER / HIGH-CARDINALITY TEXT  → e.g. "IDENTIFIER / HIGH-CARDINALITY TEXT — DO NOT FFILL"
      E. CATEGORICAL                 → e.g. "CATEGORICAL"
      F. NUMERIC (already numeric dtype)

    Your cleaning logic must branch per type. No one-size-fits-all operations.

    ─────────────────────────────────────────
    RULE 1 — DATE HANDLING
    ─────────────────────────────────────────
    TYPE A (ALREADY VALID ISO DATE):
      - ONLY do: df[col] = pd.to_datetime(df[col], errors='coerce')
      - DO NOT apply dayfirst=True — it will FLIP unambiguous dates like 2022-11-05 → 2022-05-11
      - DO NOT re-parse values that are already valid
      - After casting, fill nulls with ffill then bfill ONLY
      - MANDATORY FINAL STEP — format to unified ISO string:
          df[col] = df[col].dt.strftime('%Y-%m-%d')

    TYPE B (DISGUISED DATE — mixed/ambiguous formats):
      USE THIS EXACT PATTERN verbatim — do not deviate:

          # Step 1: snapshot original BEFORE any mutation
          _backup = df[col].copy()

          # Step 2: normalize separators → dashes, blank strings → NaN
          df[col] = df[col].replace(r'^\s*$', np.nan, regex=True)
          df[col] = df[col].astype(str).str.strip()
          df[col] = df[col].str.replace('.', '-', regex=False)
          df[col] = df[col].str.replace('/', '-', regex=False)
          df[col] = df[col].replace('nan', np.nan)

          # Step 3: try BOTH dayfirst variants on the normalized column
          _norm        = df[col].copy()
          parsed_day   = pd.to_datetime(_norm, errors='coerce', dayfirst=True)
          parsed_month = pd.to_datetime(_norm, errors='coerce', dayfirst=False)

          # Step 4: keep whichever recovers MORE non-null values
          parsed = parsed_day if parsed_day.notna().sum() >= parsed_month.notna().sum() else parsed_month

          # Step 5: HARD GUARANTEE — restore any value that was non-null in backup
          #         but became NaN after parsing.  A valid original value must NEVER
          #         silently become NaN.
          _was_valid = _backup.notna()
          _now_null  = parsed.isna()
          if (_was_valid & _now_null).any():
              parsed[_was_valid & _now_null] = pd.to_datetime(
                  _backup[_was_valid & _now_null], errors='coerce'
              )

          # Step 6: write back and fill remaining NaN with neighbours
          df[col] = parsed
          df[col] = df[col].ffill().bfill()

          # Step 7: MANDATORY — unify ALL dates to YYYY-MM-DD string
          if pd.api.types.is_datetime64_any_dtype(df[col]):
              df[col] = df[col].dt.strftime('%Y-%m-%d')

    CRITICAL DATE INVARIANT (applies to BOTH types):
      - A value that was non-null BEFORE cleaning must NEVER be null AFTER cleaning
      - The backup/restore step in Type B is the hard enforcement of this rule
      - ALL date columns MUST end as YYYY-MM-DD strings — no slashes, no dots, no mixed formats

    ─────────────────────────────────────────
    RULE 2 — NUMERIC HANDLING
    ─────────────────────────────────────────
    TYPE C (DISGUISED NUMERIC):
      - Strip non-numeric noise: df[col] = df[col].astype(str).str.replace(r'[^\d.\-]', '', regex=True)
      - Convert: df[col] = pd.to_numeric(df[col], errors='coerce')
      - Fill nulls with MEDIAN: df[col] = df[col].fillna(df[col].median())
      - NEVER use ffill/bfill for numeric columns

    TYPE F (already numeric dtype):
      - Fill nulls with MEDIAN only
      - NEVER use ffill/bfill for numeric columns

    ─────────────────────────────────────────
    RULE 3 — IDENTIFIER / HIGH-CARDINALITY TEXT
    ─────────────────────────────────────────
    TYPE D:
      - NEVER fill nulls with ffill, bfill, mode, or "Unknown"
      - Rows where an IDENTIFIER column is null must be DROPPED:
          df = df.dropna(subset=[col])
      - Strip whitespace only: df[col] = df[col].str.strip()
      - DO NOT apply Title Case to identifiers (names, IDs must stay as-is)

    ─────────────────────────────────────────
    RULE 4 — CATEGORICAL HANDLING
    ─────────────────────────────────────────
    TYPE E:
      - Strip whitespace: df[col] = df[col].str.strip()
      - Standardize to Title Case: df[col] = df[col].str.title()
      - Fill nulls with MODE (most frequent value):
          df[col] = df[col].fillna(df[col].mode()[0])
      - NEVER use ffill/bfill for categorical columns

    ─────────────────────────────────────────
    RULE 5 — ROW CLEANING
    ─────────────────────────────────────────
      - Remove fully duplicate rows: df = df.drop_duplicates()
      - Remove rows where ALL values are null: df = df.dropna(how='all')
      - Drop rows where any IDENTIFIER column is null (see Rule 3)
      - Process drops BEFORE imputation so fills don't propagate into bad rows

    ─────────────────────────────────────────
    RULE 6 — ORDER OF OPERATIONS (MANDATORY)
    ─────────────────────────────────────────
    Execute in this exact order to prevent cross-row contamination:
      1. Drop all-null rows
      2. Drop rows with null IDENTIFIER columns
      3. Remove duplicate rows
      4. Then clean/convert each column (numeric, date, categorical)
      5. Then impute remaining nulls per type (median / mode / ffill for dates only)

    ─────────────────────────────────────────
    RULE 7 — FINAL SAFETY CHECK
    ─────────────────────────────────────────
      - Assert no NaN remains in numeric or categorical columns
      - Date columns may have NaN only if no valid neighbor exists for ffill/bfill
      - DO NOT blindly replace all remaining NaN with "Unknown"
      - DO NOT apply ffill globally across the dataframe

    ══════════════════════════════════════════
    STRICT OUTPUT RULES:
    - `df` is already loaded. Do NOT call pd.read_csv().
    - Import pandas as pd and numpy as np at the top.
    - Only use column names that appear in the DATA SAMPLE above.
    - Return ONLY raw executable Python. No markdown fences. No comments. No explanation.
    """

    response = llm.invoke(prompt)
    clean_code = response.content.replace("```python", "").replace("```", "").strip()
    print("\n📝 GENERATED CLEANING CODE:\n", clean_code)
    return {"code": clean_code, "iteration": state.get("iteration", 0) + 1}


def executor_node(state: AgentState):
    path, err = execute_wrangling(state['code'], state['file_path'])
    if err:
        return {"error": err}

    df_original = pd.read_csv(state['file_path'])
    df_cleaned  = pd.read_csv(path)

    summary = []

    rows_dropped = len(df_original) - len(df_cleaned)
    if rows_dropped > 0:
        summary.append(f"Removed {rows_dropped} duplicate, empty, or identifier-null rows")

    for col in df_original.columns:
        if col not in df_cleaned.columns:
            continue

        orig_nulls  = df_original[col].isnull().sum()
        clean_nulls = df_cleaned[col].isnull().sum()

        orig_null_rate  = orig_nulls  / max(len(df_original), 1)
        clean_null_rate = clean_nulls / max(len(df_cleaned),  1)

        if clean_null_rate > orig_null_rate + 0.01:
            # Null rate genuinely increased — real data loss
            summary.append(
                f"⚠️ WARNING '{col}': null rate rose "
                f"{round(orig_null_rate*100,1)}% → {round(clean_null_rate*100,1)}% "
                f"— check generated code"
            )
        elif orig_nulls > 0 and clean_null_rate <= orig_null_rate:
            nulls_resolved = orig_nulls - clean_nulls
            if nulls_resolved > 0:
                summary.append(f"'{col}': resolved {nulls_resolved} missing values")

        if df_original[col].dtype != df_cleaned[col].dtype:
            summary.append(
                f"'{col}': type converted {df_original[col].dtype} → {df_cleaned[col].dtype}"
            )
        elif not df_original[col].astype(str).reset_index(drop=True).equals(
            df_cleaned[col].astype(str).reset_index(drop=True)
        ):
            summary.append(f"'{col}': values standardized")

    if not summary:
        summary = ["Warning: No changes detected. Check terminal — the generated code may need review."]

    return {"output_path": path, "summary": summary, "error": None}


def should_continue(state: AgentState):
    if state.get("error") and state.get("iteration", 0) < 3:
        return "programmer"
    return END


workflow = StateGraph(AgentState)
workflow.add_node("analyzer", analyzer_node)
workflow.add_node("programmer", programmer_node)
workflow.add_node("executor", executor_node)

workflow.set_entry_point("analyzer")
workflow.add_edge("analyzer", "programmer")
workflow.add_edge("programmer", "executor")
workflow.add_conditional_edges("executor", should_continue)

wrangler_agent = workflow.compile()