
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

TAXONOMY = {
    "Procurement": ["purchase order","po ","requisition","supplier","approval","buyer","procurement","rfq"],
    "Inventory": ["inventory","stock","item","material","subinventory","locator","transfer","receipt"],
    "Costing": ["cost","costing","valuation","receipt accounting","cost management"],
    "Order Management": ["sales order","shipment","delivery","fulfillment","ship confirm"],
    "Payables": ["invoice","payable","payment","supplier invoice","validation"],
    "Receivables": ["receivable","customer invoice","collection","receipt application"],
    "General Ledger": ["journal","ledger","period","close","reconciliation","trial balance","coa"],
    "Security & Access": ["access","role","password","privilege","login","permission","security"],
    "Integration": ["interface","integration","api","webservice","oic","ess","scheduled process","import"],
    "Reporting": ["report","otbi","bip","bi publisher","dashboard","extract","template"],
    "Technical": ["error","exception","screen","performance","slow","not working","bug"]
}

TEAM_MAP = {
    "Procurement":"SCM Procurement","Inventory":"SCM Inventory","Costing":"SCM Costing",
    "Order Management":"Order Management","Payables":"Finance AP","Receivables":"Finance AR",
    "General Ledger":"Finance GL","Security & Access":"Security / IAM",
    "Integration":"Technical Integration","Reporting":"BI / Reporting","Technical":"Technical Support",
    "Other / Needs Review":"L1 Functional Triage"
}

RCA_RULES = {
    "Approval Workflow Issue":["approval","approve","workflow","doa","hierarchy"],
    "Access / Role Issue":["access","role","privilege","permission","login","password","security"],
    "Master Data Issue":["supplier","item","customer","site","bank","location","uom","category","master"],
    "Integration / Interface Failure":["interface","integration","api","oic","webservice","import","scheduled process","ess"],
    "Report / Data Output Issue":["report","otbi","bip","dashboard","output","template","analytics"],
    "Configuration / Setup Issue":["setup","configuration","configure","mapping","rule","parameter","profile","option"],
    "Transaction Processing Issue":["invoice","receipt","po","journal","order","transaction","validation","accounting"],
    "User Training / How-To":["how to","need assistance","guidance","clarification","process","training","help"],
    "Data Quality Issue":["wrong","incorrect","mismatch","duplicate","missing","invalid","not showing"]
}

def clean(x):
    return re.sub(r"\s+", " ", str(x).lower()).strip()

def detect_text_columns(df):
    preferred = ["Description","Summary","Subject","Title","Resolution","Request Closure Comments","Closure Comments","Request Type","Resolution Notes","Comments"]
    cols = [c for c in preferred if c in df.columns]
    if cols: return cols
    obj = [c for c in df.columns if df[c].dtype == "object"]
    if not obj: return [df.columns[0]]
    return sorted(obj, key=lambda c: df[c].astype(str).str.len().mean(), reverse=True)[:4]

def build_text(df, cols=None):
    cols = cols or detect_text_columns(df)
    text = pd.Series([""]*len(df), index=df.index)
    for c in cols:
        text = text + " " + df[c].fillna("").astype(str)
    return text.apply(clean)

def rule_label(text, rules, default):
    scores = {k: sum(1 for w in words if w in text) for k, words in rules.items()}
    label = max(scores, key=scores.get)
    return label if scores[label] > 0 else default

def weak_labels(df):
    text = build_text(df)
    modules = text.apply(lambda t: rule_label(t, TAXONOMY, "Other / Needs Review"))
    rcas = text.apply(lambda t: rule_label(t, RCA_RULES, "Requires Functional Review"))
    return modules, rcas

class TicketLearningEngine:
    def __init__(self):
        self.text_cols = None
        self.module_model = None
        self.rca_model = None
        self.kb_vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=12000)
        self.kb_matrix = None
        self.kb_df = None

    def train(self, df):
        df = df.copy()
        self.text_cols = detect_text_columns(df)
        df["_text"] = build_text(df, self.text_cols)
        weak_module, weak_rca = weak_labels(df)

        module_col = next((c for c in ["Correct Module","Resolved Module","Predicted Module","Module"] if c in df.columns), None)
        rca_col = next((c for c in ["Correct RCA","Resolved RCA","Predicted RCA","RCA"] if c in df.columns), None)

        df["_module_label"] = df[module_col].fillna(weak_module) if module_col else weak_module
        df["_rca_label"] = df[rca_col].fillna(weak_rca) if rca_col else weak_rca

        X = df["_text"].astype(str)
        self.module_model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=12000)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
        self.rca_model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=12000)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
        self.module_model.fit(X, df["_module_label"].astype(str))
        self.rca_model.fit(X, df["_rca_label"].astype(str))

        self.kb_df = df.copy()
        self.kb_matrix = self.kb_vectorizer.fit_transform(X)
        return {"records_trained": len(df), "module_classes": sorted(df["_module_label"].astype(str).unique()), "rca_classes": sorted(df["_rca_label"].astype(str).unique()), "text_columns": self.text_cols}

    def predict_one(self, text):
        t = clean(text)
        module = self.module_model.predict([t])[0]
        rca = self.rca_model.predict([t])[0]
        module_conf = int(max(self.module_model.predict_proba([t])[0]) * 100)
        rca_conf = int(max(self.rca_model.predict_proba([t])[0]) * 100)
        conf = int(round((module_conf * 0.6) + (rca_conf * 0.4)))
        if conf >= 85: action = "Auto-route to recommended team"
        elif conf >= 70: action = "Route with team lead review"
        else: action = "Manual triage required"
        return {"Predicted Module": module, "Recommended Team": TEAM_MAP.get(module, "L1 Functional Triage"), "Predicted RCA": rca, "Module Confidence %": module_conf, "RCA Confidence %": rca_conf, "Confidence %": conf, "Routing Action": action}

    def predict_dataframe(self, df):
        text = build_text(df, self.text_cols)
        rows = [self.predict_one(t) for t in text]
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    def similar_tickets(self, text, top_n=5):
        q = self.kb_vectorizer.transform([clean(text)])
        sims = cosine_similarity(q, self.kb_matrix).flatten()
        idx = sims.argsort()[::-1][:top_n]
        out = self.kb_df.iloc[idx].copy()
        out["Similarity %"] = (sims[idx] * 100).round(1)
        cols = [c for c in ["Request ID","Description","Resolution","Request Closure Comments","_module_label","_rca_label","Similarity %"] if c in out.columns]
        return out[cols]
