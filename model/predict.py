"""線上推論與可解釋分析（SHAP 值 + 參考專案 HAN 句子重要度）。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from model.features import FEATURE_META, merge_user_case  # noqa: E402
from model.train import MODEL_BUNDLE_PATH, restore_consolation  # noqa: E402
from parsing.extract_rules import INJURY_LEVEL_NAMES  # noqa: E402


class VerdictPredictor:
    def __init__(self, bundle_path: Path = MODEL_BUNDLE_PATH):
        self.bundle = joblib.load(bundle_path)
        self.fb = self.bundle["feature_builder"]
        self.clf = self.bundle["clf"]
        self.reg_ratio = self.bundle["reg_ratio"]
        self.reg_fault = self.bundle["reg_fault"]
        self.reg_consol = self.bundle["reg_consol"]
        self.consolation_target_transform = self.bundle.get("consolation_target_transform", "identity")
        self.han = self.bundle["han"]
        self.metrics = self.bundle.get("metrics", {})
        self.explainer = shap.TreeExplainer(self.reg_ratio)
        # 預先快取 LightGBM 樹結構與 SVD 語意主題，供單案 <3ms 即時追蹤決策路徑
        self._clf_trees = self.clf.booster_.dump_model()["tree_info"]
        self._ratio_trees = self.reg_ratio.booster_.dump_model()["tree_info"]
        self._fault_trees = self.reg_fault.booster_.dump_model()["tree_info"]
        self._consol_trees = self.reg_consol.booster_.dump_model()["tree_info"]
        self._svd_hints = self._build_svd_hints()

    def predict_one(self, text: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        feats = merge_user_case(text, overrides)
        row_df = pd.DataFrame([feats])
        X = self.fb.transform(row_df)

        # 1. 勝敗訴機率與預測類別
        proba = self.clf.predict_proba(X)[0]
        classes = list(self.clf.classes_)
        class_probs = {c: round(float(p), 4) for c, p in zip(classes, proba)}
        top_idx = int(np.argmax(proba))
        label = classes[top_idx]
        confidence = round(float(proba[top_idx]), 2)

        # 2. 判賠比例、過失比例、精神慰撫金預測
        raw_ratio = float(np.clip(self.reg_ratio.predict(X)[0], 0.0, 1.0))
        raw_fault = float(np.clip(self.reg_fault.predict(X)[0], 0.0, 1.0))
        raw_consol = float(restore_consolation(
            self.reg_consol.predict(X), self.consolation_target_transform
        )[0])

        if label == "原告敗訴":
            pred_ratio = 0.0
            pred_consol = 0
        else:
            pred_ratio = round(raw_ratio, 3)
            pred_consol = int(round(raw_consol / 5000) * 5000)
            if feats.get("claim_consolation", 0) > 0:
                pred_consol = min(pred_consol, int(feats["claim_consolation"]))

        claim_amt = int(feats.get("claim_amount") or 0)
        pred_award = int(round(claim_amt * pred_ratio / 100) * 100) if claim_amt > 0 else pred_consol
        pred_fault = round(raw_fault, 2)

        # 3. SHAP 可解釋分析（針對判賠比例模型計算各結構化特徵之 SHAP 貢獻）
        shap_vals = self.explainer.shap_values(X)[0]
        factors = self._build_shap_factors(text, feats, shap_vals)

        # 4. 參考專案 HAN 句子重要度（Attention 權重）
        _, sentence_scores = self.han.encode_with_attention(text)

        # 5. 即時追蹤四組 LightGBM 決策樹關鍵路徑與投票收斂（供專家檢視模式可視化）
        decision_trace = self._build_decision_trace(
            X[0], label, pred_ratio, pred_fault, pred_consol
        )

        feats["injury_level_name"] = INJURY_LEVEL_NAMES.get(int(feats.get("injury_level", 0)), "未指定")
        feats["injury_terms_str"] = "、".join(feats.get("injury_terms") or []) or "無特定傷勢關鍵詞"

        return {
            "label": label,
            "confidence": confidence,
            "class_probs": class_probs,
            "predicted_ratio": pred_ratio,
            "predicted_award": pred_award,
            "predicted_fault": pred_fault,
            "predicted_consolation": pred_consol,
            "structured": feats,
            "factors": factors,
            "sentence_scores": sentence_scores,
            "decision_trace": decision_trace,
            "metrics": self.metrics,
        }

    def _build_shap_factors(
        self, text: str, feats: dict[str, Any], shap_vals: np.ndarray
    ) -> list[dict[str, Any]]:
        """只挑出本案實際發生/填寫之特徵，依 |SHAP| 排序並轉為 0~1 相對權重與原文對應詞。"""
        active = []
        for i, col in enumerate(self.fb.numeric_feature_names()):
            val = feats.get(col, 0)
            if val is None or (not val and not col.endswith("_occupation")):
                continue
            sv = float(shap_vals[i])
            if abs(sv) < 1e-4:
                continue
            cn_name, candidate_terms = FEATURE_META.get(col, (col, ()))
            matched_term = next((kw for kw in candidate_terms if kw in (text or "")), cn_name)
            effect = 1 if sv >= 0 else -1
            active.append({
                "feature": col,
                "name": cn_name,
                "term": matched_term,
                "effect": effect,
                "raw_shap": sv,
            })

        active.sort(key=lambda d: abs(d["raw_shap"]), reverse=True)
        top = active[:6]
        max_abs = max((abs(d["raw_shap"]) for d in top), default=1.0)
        for d in top:
            d["weight"] = round(min(1.0, max(0.08, abs(d["raw_shap"]) / (max_abs * 1.1))), 2)
        return top

    def _build_svd_hints(self) -> dict[str, str]:
        hints: dict[str, str] = {}
        svd = getattr(self.fb, "svd", None)
        tfidf = getattr(self.fb, "tfidf", None)
        if svd is None or tfidf is None or not hasattr(svd, "components_"):
            return hints
        try:
            vocab = tfidf.get_feature_names_out()
            for k in range(svd.components_.shape[0]):
                comp = svd.components_[k]
                pos = [str(vocab[i]) for i in np.argsort(comp)[-4:][::-1]]
                neg = [str(vocab[i]) for i in np.argsort(comp)[:3]]
                hints[f"text_svd_{k}"] = f"正向詞：{'、'.join(pos)}｜負向詞：{'、'.join(neg)}"
        except Exception:
            pass
        return hints

    def _feat_label(self, fname: str) -> str:
        if fname in FEATURE_META:
            return FEATURE_META[fname][0]
        if fname.startswith("text_svd_"):
            try:
                return f"案情語意 SVD#{int(fname.split('_')[-1]) + 1}"
            except ValueError:
                return fname
        return fname

    def _trace_one_tree(self, tree_node: dict, x_vec: np.ndarray, feat_names: list[str]) -> tuple[list[dict], float]:
        steps: list[dict] = []
        node = tree_node
        while "split_feature" in node:
            fidx = int(node["split_feature"])
            fname = feat_names[fidx] if fidx < len(feat_names) else f"f{fidx}"
            val = float(x_vec[fidx]) if fidx < len(x_vec) else 0.0
            thr = float(node["threshold"])
            dec = node.get("decision_type", "<=")
            default_left = bool(node.get("default_left", True))
            if np.isnan(val):
                go_left = default_left
                op = "缺值→左" if go_left else "缺值→右"
            else:
                go_left = (val <= thr) if dec == "<=" else (val < thr)
                op = "≤" if go_left else ">"
            steps.append({
                "feature": fname,
                "label": self._feat_label(fname),
                "value": None if np.isnan(val) else round(val, 4),
                "threshold": round(thr, 4),
                "go_left": go_left,
                "op": op,
                "gain": round(float(node.get("split_gain", 0.0)), 2),
                "svd_hint": self._svd_hints.get(fname, ""),
            })
            node = node["left_child"] if go_left else node["right_child"]
        return steps, float(node["leaf_value"])

    def _build_decision_trace(
        self,
        x_vec: np.ndarray,
        pred_label: str,
        pred_ratio: float,
        pred_fault: float,
        pred_consol: int,
    ) -> dict[str, Any]:
        feat_names = list(getattr(self.fb, "feature_names_", self.fb.numeric_feature_names()))
        classes = list(self.clf.classes_)
        n_cls = len(classes)
        n_iters = len(self._clf_trees) // max(1, n_cls)

        # 1. 三分類 120 輪投票收斂曲線 + 挑選對預測類別最具代表性的關鍵樹
        cum_scores = [0.0] * n_cls
        sample_iters = sorted({1, 5, 10, 20, 30, 45, 60, 80, 100, n_iters})
        sample_set = {it for it in sample_iters if 1 <= it <= n_iters}
        curve: list[dict[str, Any]] = []
        pred_cidx = classes.index(pred_label) if pred_label in classes else 0
        best_clf_tree: dict[str, Any] | None = None

        for it in range(n_iters):
            for ci in range(n_cls):
                t = self._clf_trees[it * n_cls + ci]
                steps, leaf = self._trace_one_tree(t["tree_structure"], x_vec, feat_names)
                cum_scores[ci] += leaf
                if ci == pred_cidx and it >= 1 and len(steps) >= 2:
                    score = leaf if leaf > 0 else abs(leaf) * 0.25
                    if best_clf_tree is None or score > best_clf_tree["_score"]:
                        best_clf_tree = {
                            "_score": score,
                            "iter": it + 1,
                            "tree_index": int(t["tree_index"]),
                            "leaf": round(leaf, 4),
                            "steps": steps,
                        }
            if (it + 1) in sample_set:
                arr = np.array(cum_scores, dtype=float)
                exps = np.exp(arr - np.max(arr))
                probs = exps / np.sum(exps)
                curve.append({
                    "iter": it + 1,
                    "probs": {classes[i]: round(float(probs[i]) * 100, 1) for i in range(n_cls)},
                })

        if best_clf_tree is None and self._clf_trees:
            t0 = self._clf_trees[pred_cidx]
            steps0, leaf0 = self._trace_one_tree(t0["tree_structure"], x_vec, feat_names)
            best_clf_tree = {"iter": 1, "tree_index": int(t0["tree_index"]), "leaf": round(leaf0, 4), "steps": steps0}
        if best_clf_tree:
            best_clf_tree.pop("_score", None)

        # 2. 迴歸模型關鍵樹（判賠比例取影響最大調整樹；過失與慰撫金取第 1 棵根決策樹）
        def pick_reg_tree(trees: list[dict], prefer_first: bool = False) -> dict[str, Any]:
            if not trees:
                return {"iter": 0, "leaf": 0.0, "base": 0.0, "steps": []}
            steps0, leaf0 = self._trace_one_tree(trees[0]["tree_structure"], x_vec, feat_names)
            if prefer_first or len(trees) == 1:
                return {"iter": 1, "leaf": round(leaf0, 4), "base": round(leaf0, 4), "steps": steps0}
            best = {"iter": 1, "leaf": round(leaf0, 4), "base": round(leaf0, 4), "steps": steps0, "_abs": -1.0}
            for idx in range(1, len(trees)):
                st, lf = self._trace_one_tree(trees[idx]["tree_structure"], x_vec, feat_names)
                if len(st) >= 2 and abs(lf) > best["_abs"]:
                    best = {"iter": idx + 1, "leaf": round(lf, 4), "base": round(leaf0, 4), "steps": st, "_abs": abs(lf)}
            best.pop("_abs", None)
            return best

        ratio_tree = pick_reg_tree(self._ratio_trees, prefer_first=False)
        fault_tree = pick_reg_tree(self._fault_trees, prefer_first=True)
        consol_tree = pick_reg_tree(self._consol_trees, prefer_first=True)

        return {
            "num_trees": {
                "clf": len(self._clf_trees),
                "clf_iters": n_iters,
                "ratio": len(self._ratio_trees),
                "fault": len(self._fault_trees),
                "consol": len(self._consol_trees),
            },
            "clf_curve": curve,
            "trees": {
                "clf": {
                    **(best_clf_tree or {"iter": 1, "leaf": 0.0, "steps": []}),
                    "target_label": pred_label,
                    "leaf_display": f"{(best_clf_tree or {}).get('leaf', 0.0):+.4f}",
                    "leaf_sub": f"投票推向「{pred_label}」",
                },
                "ratio": {
                    **ratio_tree,
                    "leaf_display": f"{ratio_tree['leaf'] * 100:+.1f}%",
                    "leaf_sub": f"120 樹累計 {round(pred_ratio * 100)}%",
                    "base_pct": round(ratio_tree["base"] * 100, 1),
                },
                "fault": {
                    **fault_tree,
                    "leaf_display": f"{fault_tree['leaf'] * 100:+.1f}%",
                    "leaf_sub": f"100 樹累計 {round(pred_fault * 100)}%",
                },
                "consol": {
                    **consol_tree,
                    "transform": self.consolation_target_transform,
                    "leaf_display": f"{consol_tree['leaf']:.2f}" if self.consolation_target_transform == "log1p" else f"${int(round(consol_tree['leaf'])):,}",
                    "leaf_sub": f"100 樹還原 ${pred_consol:,}",
                },
            },
        }
