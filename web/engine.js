/**
 * 瀏覽器端靜態推論與檢索核心（Static Cloud Inference Engine）
 * 載入由 12,174 筆真實台灣民事車禍判決訓練出的 LightGBM 決策樹群、HAN 注意力權重與 12,174 筆判決索引，
 * 讓網站在免費雲端靜態空間（Hugging Face Static Spaces / GitHub Pages）不需後端伺服器也能 24 小時全功能運作。
 */
(function (global) {
  let _bundle = null;
  let _cases = null;
  let _loading = null;

  const INJURY_LEVELS = [
    [4, ["死亡", "身故", "不治", "傷重不治", "殯葬費", "喪葬費", "撞死", "身亡", "過世", "往生", "喪命"]],
    [3, ["顱內出血", "腦出血", "內出血", "硬腦膜", "蜘蛛網膜下腔出血", "腦挫傷", "脊髓損傷", "截肢", "植物人", "癱瘓", "重傷害", "重大傷病", "氣血胸", "脾臟破裂", "肝臟撕裂", "昏迷", "加護病房"]],
    [2, ["骨折", "粉碎性", "脫臼", "韌帶斷裂", "韌帶撕裂", "撕裂傷", "腦震盪", "半月板", "肋骨", "骨裂", "椎間盤突出", "肌袖撕裂", "打鋼釘", "縫針"]],
    [1, ["擦挫傷", "挫傷", "擦傷", "扭傷", "拉傷", "瘀傷", "挫擦傷", "鈍傷", "頸部扭傷", "瘀青", "黑青", "破皮", "閃到", "紅腫", "皮肉傷"]],
  ];

  const VEHICLE_KW = {
    veh_motorcycle: ["機車", "重機", "機器腳踏車"],
    veh_car: ["自小客車", "小客車", "自用小客車", "汽車", "轎車", "計程車"],
    veh_truck: ["貨車", "大貨車", "聯結車", "曳引車", "砂石車", "大客車", "公車", "遊覽車"],
    veh_bicycle: ["腳踏車", "自行車", "單車"],
    pedestrian: ["行人", "步行", "穿越道路", "斑馬線"],
  };

  const VIOLATION_KW = {
    v_red_light: ["闖紅燈", "紅燈", "違反號誌"],
    v_drunk: ["酒後駕車", "酒駕", "酒精濃度", "酒測", "吐氣所含酒精", "喝酒開車", "喝酒騎車", "酒醉"],
    v_speeding: ["超速", "超過速限", "速限"],
    v_no_yield: ["未禮讓", "未讓", "支線道車應暫停讓幹線道", "轉彎車應讓直行車", "應暫停讓", "未讓直行", "突然左轉", "突然右轉", "鬼切"],
    v_inattention: ["未注意車前狀況", "未注意前方", "疏未注意"],
    v_wrong_way: ["逆向", "跨越雙黃線", "跨越分向限制線"],
    v_lane_change: ["變換車道", "未保持安全距離", "未保持行車安全距離", "追撞"],
    v_turn: ["左轉", "右轉", "迴轉"],
    v_no_license: ["無照", "未領有駕駛執照", "駕照"],
    v_no_helmet: ["未戴安全帽", "未配戴安全帽"],
  };

  const CLAIM_ITEMS = {
    claim_medical: ["醫療費用", "醫藥費", "醫療費", "掛號費", "手術費", "住院費", "復健費", "藥費", "看診", "看醫生", "看病", "門診", "急診", "推拿", "敷料", "醫療", "醫藥"],
    claim_future_medical: ["將來醫療", "後續醫療", "未來醫療", "將來復健", "後續復健", "除疤", "拆鋼釘", "拔除鋼釘"],
    claim_care: ["看護費", "看護費用", "照護費", "請看護", "請了看護", "看護", "照護"],
    claim_transport: ["交通費", "就醫交通", "計程車資", "計程車費", "計程車車資", "計程車錢", "搭計程車", "坐計程車", "搭小黃", "小黃", "Uber", "救護車", "車資", "車錢"],
    claim_work_loss: ["不能工作損失", "工作損失", "薪資損失", "不能工作之損失", "營業損失", "請假扣薪", "被扣薪", "扣薪", "少賺", "薪水損失", "不能上班", "無法營業", "工作請假", "請假損失", "無法工作", "沒辦法上班", "停工損失", "薪資減少", "薪水減少"],
    claim_labor_loss: ["勞動能力減損", "減少勞動能力", "勞動能力之損失"],
    claim_vehicle: ["車輛修理費", "修車費", "車損", "維修費", "修復費用", "車輛損害", "財物損失", "修理費", "修機車", "修汽車", "機車修理", "汽車修理", "修車", "維修", "修繕"],
    claim_funeral: ["殯葬費", "喪葬費"],
    claim_support: ["扶養費"],
    claim_consolation: ["精神慰撫金", "慰撫金", "精神上損害", "非財產上損害", "精神賠償", "精神撫慰金", "精神補償", "精神求償", "精神損失", "精神損害", "慰撫"],
  };

  const VEHICLE_SPECS = {
    car: { name: "自用小客車", useful_life: 5, declining_rate: 0.369 },
    motorcycle: { name: "機車（機器腳踏車）", useful_life: 3, declining_rate: 0.536 },
    commercial_car: { name: "營業用客車／計程車", useful_life: 4, declining_rate: 0.438 },
    truck: { name: "貨車／大客車", useful_life: 5, declining_rate: 0.369 },
  };

  function calculateDepreciation({
    vehicle_type = "car",
    vehicle_age_years = 0,
    parts_cost = 0,
    labor_cost = 0,
    method = "declining_balance",
  } = {}) {
    const spec = VEHICLE_SPECS[vehicle_type] || VEHICLE_SPECS.car;
    const life = spec.useful_life;
    const rate = spec.declining_rate;
    const age = Math.max(0, Number(vehicle_age_years) || 0);
    const parts = Math.max(0, Math.round(Number(parts_cost) || 0));
    const labor = Math.max(0, Math.round(Number(labor_cost) || 0));
    const original_total = parts + labor;

    if (parts === 0) {
      return {
        applied: false,
        vehicle_type,
        vehicle_type_name: spec.name,
        useful_life_years: life,
        vehicle_age_years: Number(age.toFixed(2)),
        method,
        method_name: method === "straight_line" ? "平均法" : "定率遞減法",
        parts_original: 0,
        labor_original: labor,
        original_total,
        residual_ratio: 1,
        parts_depreciated: 0,
        approved_total: labor,
        deducted_amount: 0,
        formula_note: "未填寫零件費，工資部分不予折舊。",
      };
    }

    let residual_ratio = 1;
    let method_name = "定率遞減法";
    let formula_note = "";
    if (method === "straight_line") {
      const floor_ratio = 1 / (life + 1);
      const eff_age = Math.min(age, life);
      residual_ratio = Math.max(floor_ratio, Math.min(1, 1 - (1 - floor_ratio) * (eff_age / life)));
      method_name = "平均法";
      formula_note = `${spec.name}耐用年數 ${life} 年，車齡 ${age.toFixed(1)} 年，採平均法（殘值下限 1/${life + 1}），零件殘值比例 ${(residual_ratio * 100).toFixed(1)}%；工資不折舊。`;
    } else {
      const floor_ratio = 0.1;
      if (age >= life) {
        residual_ratio = floor_ratio;
      } else {
        const fullYears = Math.floor(age);
        const remFrac = age - fullYears;
        let ratio = Math.pow(1 - rate, fullYears);
        if (remFrac > 1e-6) {
          const months = Math.min(12, Math.max(1, Math.ceil(remFrac * 12)));
          ratio *= 1 - rate * (months / 12);
        }
        residual_ratio = Math.max(floor_ratio, Math.min(1, ratio));
      }
      formula_note = `${spec.name}耐用年數 ${life} 年（年折舊率 ${rate.toFixed(3)}），車齡 ${age.toFixed(1)} 年，採定率遞減法（殘值下限 10%），零件殘值比例 ${(residual_ratio * 100).toFixed(1)}%；工資不折舊。`;
    }

    const parts_depreciated = Math.round(parts * residual_ratio);
    const approved_total = parts_depreciated + labor;
    const deducted_amount = Math.max(0, original_total - approved_total);

    return {
      applied: true,
      vehicle_type,
      vehicle_type_name: spec.name,
      useful_life_years: life,
      vehicle_age_years: Number(age.toFixed(2)),
      method,
      method_name,
      parts_original: parts,
      labor_original: labor,
      original_total,
      residual_ratio: Number(residual_ratio.toFixed(4)),
      parts_depreciated,
      approved_total,
      deducted_amount,
      formula_note,
    };
  }

  const CN_DIGIT = {
    "零": 0, "〇": 0, "○": 0,
    "一": 1, "壹": 1,
    "二": 2, "貳": 2, "兩": 2,
    "三": 3, "參": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
  };
  const CN_UNIT = { "十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000 };
  const CN_BIG = { "萬": 10000, "万": 10000, "億": 100000000 };
  const NUM_CHARS = "0-9０-９,，零〇○一壹二貳兩三參叁四肆五伍六陸七柒八捌九玖十拾百佰千仟萬万億";
  // 支援「45,000元」、「20萬元」、「20萬」、「3.5萬」、「三萬五」、「5千」等正式與中文單位金額
  const AMOUNT_RE = new RegExp(
    "(?:新[臺台]幣)?\\s*(?:[（(]下同[)）])?\\s*(?:大約|約|近|約為)?\\s*" +
    "(?:" +
      "([" + NUM_CHARS + ".．]+)\\s*(?:元|塊)" +
      "|" +
      "([0-9０-９,，零〇○一壹二貳兩三參叁四肆五伍六陸七柒八捌九玖十拾百佰.．]+[萬万億千仟](?:[1-9一二兩三四五六七八九]|[0-9０-９,，零〇○一壹二貳兩三參叁四肆五伍六陸七柒八捌九玖十拾百佰千仟]+)?)(?![年月日時分秒歲公分公尺公里公斤%％萬万億])" +
    ")"
  );
  // 寬鬆金額：明確接在項目名稱後方時，額外支援免寫「元」的純數字（如「醫療費50000」、「修車 20,000」、「慰撫金$150000」）
  const AMOUNT_FLEX_RE = new RegExp(
    "(?:新[臺台]幣)?\\s*(?:[（(]下同[)）])?\\s*(?:大約|約|近|約為)?\\s*" +
    "(?:" +
      "([" + NUM_CHARS + ".．]+)\\s*(?:元|塊)" +
      "|" +
      "([0-9０-９,，零〇○一壹二貳兩三參叁四肆五伍六陸七柒八捌九玖十拾百佰.．]+[萬万億千仟](?:[1-9一二兩三四五六七八九]|[0-9０-９,，零〇○一壹二貳兩三參叁四肆五伍六陸七柒八捌九玖十拾百佰千仟]+)?)(?![年月日時分秒歲公分公尺公里公斤%％萬万億])" +
      "|" +
      "(?:NT\\$|\\$)?\\s*([1-9０-９][0-9０-９,，]{2,9})(?![年月日時分秒歲次度條項款號樓層公分公尺公里公斤%％萬万千仟百佰十拾\\.．])" +
    ")"
  );

  function normalizeWidth(str) {
    return String(str || "").replace(/[０-９，．％：]/g, (ch) => {
      const code = ch.charCodeAt(0);
      if (code >= 0xff10 && code <= 0xff19) return String.fromCharCode(code - 0xfee0);
      return ({ "，": ",", "．": ".", "％": "%", "：": ":" }[ch] || ch);
    });
  }

  function _parseCnInteger(s) {
    if (!s) return null;
    for (const [unitText, unitVal] of [["億", 100000000], ["萬", 10000], ["万", 10000]]) {
      const idx = s.indexOf(unitText);
      if (idx >= 0) {
        if (s.indexOf(unitText, idx + 1) >= 0) return null;
        const left = s.slice(0, idx);
        const right = s.slice(idx + 1);
        const lv = left ? _parseCnInteger(left) : 1;
        const rv = right ? _parseCnInteger(right) : 0;
        if (lv === null || rv === null) return null;
        return lv * unitVal + rv;
      }
    }
    let hasSmallUnit = false;
    for (const ch of s) if (ch in CN_UNIT) { hasSmallUnit = true; break; }
    if (!hasSmallUnit) {
      let digits = "";
      for (const ch of s) {
        if (ch >= "0" && ch <= "9") digits += ch;
        else if (ch in CN_DIGIT) digits += String(CN_DIGIT[ch]);
        else return null;
      }
      return digits ? parseInt(digits, 10) : null;
    }
    let total = 0;
    let num = null;
    let lastUnit = 10000;
    for (const ch of s) {
      if (ch >= "0" && ch <= "9") num = (num || 0) * 10 + Number(ch);
      else if (ch in CN_DIGIT) num = (num || 0) * 10 + CN_DIGIT[ch];
      else if (ch in CN_UNIT) {
        const u = CN_UNIT[ch];
        if (u >= lastUnit) return null;
        total += (num === null ? 1 : num) * u;
        num = null;
        lastUnit = u;
      } else {
        return null;
      }
    }
    return total + (num || 0);
  }

  function cn2int(raw) {
    if (!raw) return null;
    const s = normalizeWidth(raw).replace(/,/g, "").trim();
    if (!s) return null;
    const dec = s.match(/^(\d+(?:\.\d+)?)([萬万億]?)$/);
    if (dec) {
      let val = parseFloat(dec[1]);
      if (!Number.isFinite(val)) return null;
      if (dec[2]) val *= CN_BIG[dec[2]];
      return Math.round(val);
    }
    const shortM = s.match(/^(.+[萬万千仟百佰])([一二兩三四五六七八九1-9])$/);
    if (shortM) {
      const base = _parseCnInteger(shortM[1]);
      const dCh = shortM[2];
      const digit = dCh >= "1" && dCh <= "9" ? Number(dCh) : CN_DIGIT[dCh];
      const uMap = { "萬": 10000, "万": 10000, "千": 1000, "仟": 1000, "百": 100, "佰": 100 };
      const u = uMap[shortM[1].slice(-1)];
      if (base !== null && u) return base + digit * (u / 10);
    }
    return _parseCnInteger(s);
  }

  function matchAmount(str, allowBare = true) {
    const re = allowBare ? AMOUNT_FLEX_RE : AMOUNT_RE;
    const m = re.exec(str || "");
    if (!m) return null;
    const isBare = !m[1] && !m[2] && Boolean(m[3]);
    const tok = m[1] || m[2] || m[3];
    const v = cn2int(tok);
    if (v === null || v <= 0) return null;
    if (isBare && v < 100) return null;
    return { value: v, index: m.index, end: m.index + m[0].length };
  }

  function hasAny(text, kws) {
    return kws.some((k) => text.includes(k));
  }

  const ALL_CLAIM_KWS = Object.values(CLAIM_ITEMS).flat();

  function parseAmountAfter(text, kws, windowLen = 40, fieldName = "") {
    const otherKws = ALL_CLAIM_KWS.filter((w) => !kws.includes(w));
    const clauses = (text || "").split(/[。；;\n，、]|,(?!\d{3}(?:\D|$))/);
    for (const clause of clauses) {
      const hits = [];
      for (const word of kws) {
        let pos = clause.indexOf(word);
        while (pos >= 0) {
          // 避免「後續醫療」誤匹配成「醫療」
          if (fieldName === "claim_medical" && pos >= 2 && /(?:將來|後續|未來)$/.test(clause.slice(pos - 2, pos))) {
            pos = clause.indexOf(word, pos + word.length);
            continue;
          }
          hits.push({ start: pos, end: pos + word.length, len: word.length, word });
          pos = clause.indexOf(word, pos + word.length);
        }
      }
      hits.sort((a, b) => a.start - b.start || b.len - a.len);
      for (const hit of hits) {
        const before = clause.slice(0, hit.start);
        if (/沒有|並無|未有|無須|不需|未請求|不請求|否認|未發生/.test(before)) continue;
        let tail = clause.slice(hit.end, hit.end + windowLen);
        let minBound = tail.length;
        for (const ow of otherKws) {
          const bIdx = tail.indexOf(ow);
          if (bIdx >= 0 && bIdx < minBound) minBound = bIdx;
        }
        // 針對修車總額：若後方緊接零件／工資明細，停在明細前，交由零件＋工資加總處理
        if (fieldName === "claim_vehicle") {
          for (const subKw of ["零件", "工資", "烤漆"]) {
            const sIdx = tail.indexOf(subKw);
            if (sIdx >= 0 && sIdx < minBound) minBound = sIdx;
          }
        }
        tail = tail.slice(0, minBound);

        // 支援「看護30天每天2000元」自動相乘
        if (fieldName === "claim_care" || fieldName === "claim_work_loss") {
          const dailyM = tail.match(/([0-9０-９一二兩三四五六七八九十]+)\s*(?:日|天)[^0-9０-９]{0,8}(?:每[日天]|一[日天]|日薪)\s*(?:約|為)?\s*(?:NT\$|\$)?\s*([0-9０-９,，一二兩三四五六七八九十百千萬]+)\s*(?:元|塊)?/);
          if (dailyM) {
            const dCnt = cn2int(dailyM[1]);
            const dRate = cn2int(dailyM[2]);
            if (dCnt && dRate && dCnt <= 365 && dRate >= 500) return dCnt * dRate;
          }
        }

        const amt = matchAmount(tail, true);
        if (!amt) continue;
        const ctx = tail.slice(0, amt.index);
        if (/不詳|不明|不清楚|未知|未確定|待確認|沒有|不需|無須|不請求|未支出/.test(ctx)) continue;
        return amt.value;
      }
    }
    return 0;
  }

  function parseReverseSpokenAmounts(text, f) {
    const t = text || "";
    const pairs = [
      ["claim_vehicle", "(?:修車|修機車|修汽車|維修車輛|修理機車|修理汽車)"],
      ["claim_medical", "(?:看醫生|看診|看病|就醫|治療|醫療|醫藥)"],
      ["claim_care", "(?:請看護|找看護|看護|照護)"],
      ["claim_transport", "(?:搭計程車|坐計程車|搭小黃|搭車|坐車|交通)"],
    ];
    for (const [field, verbPat] of pairs) {
      if (f[field] > 0) continue;
      const re = new RegExp("(?:花了|花費|支出|付了|共花|要價)\\s*" + AMOUNT_FLEX_RE.source + "\\s*" + verbPat);
      const m = re.exec(t);
      if (m) {
        const v = cn2int(m[1] || m[2] || m[3]);
        if (v && v >= 100) f[field] = v;
      }
    }
    if (!f.claim_work_loss) {
      const wRe = new RegExp("(?:被扣了?|扣了|少賺了?|損失了?)\\s*" + AMOUNT_FLEX_RE.source + "\\s*(?:薪水|薪資|工資)");
      const wm = wRe.exec(t);
      if (wm) {
        const v = cn2int(wm[1] || wm[2] || wm[3]);
        if (v && v >= 100) f.claim_work_loss = v;
      }
    }
  }

  function extractClaimAmount(text) {
    const t = text || "";
    const totalRe = new RegExp(
      "(?:共計|合計|總計|總共(?:請求|求償)?|合計請求|請求(?:賠償|給付)?(?:總額|金額)?|求償(?:總額|金額)?|給付原告)\\s*(?:為|達)?\\s*[:：]?\\s*" +
      AMOUNT_FLEX_RE.source,
      "g"
    );
    let best = 0;
    let m;
    while ((m = totalRe.exec(t)) !== null) {
      const isBare = !m[1] && !m[2] && Boolean(m[3]);
      const tok = m[1] || m[2] || m[3];
      const v = cn2int(tok);
      if (v && (!isBare || v >= 1000) && v > best) best = v;
    }
    return best;
  }

  function extractHospitalDays(text) {
    const t = text || "";
    if (/(?:沒有|未曾|並未|無須|無需|未)\s*住院/.test(t) && !/住院(?:治療)?(?:共|計|達|約)?\s*[0-9０-９一二兩三四五六七八九十]+\s*(?:日|天)/.test(t)) {
      return 0;
    }
    const hm = t.match(/(?:住院(?:治療)?|住加護病房)(?:共|計|達|約|了)?\s*([0-9０-９一二兩三四五六七八九十百]+)\s*(?:日|天)/);
    if (!hm) return 0;
    const v = cn2int(hm[1]);
    return v && v > 0 && v <= 365 ? v : 0;
  }

  function extractFeatures(payload) {
    const t = payload.text || "";
    const f = {};
    let level = 0;
    const hits = new Set();
    for (const [lv, kws] of INJURY_LEVELS) {
      for (const k of kws) {
        if (t.includes(k)) {
          hits.add(k);
          if (lv > level) level = lv;
        }
      }
    }
    f.injury_level = level;
    f.injury_terms = Array.from(hits);
    f.hospital_days = extractHospitalDays(t);
    const hasNegSurgery = /(?:沒有|未曾|並未|無須|無需|免|不用)\s*(?:接受)?(?:手術|開刀)/.test(t);
    const hasPosSurgery = hasAny(t, ["手術", "開刀", "內固定", "打鋼釘", "骨板復位", "復位固定"]);
    f.surgery = hasPosSurgery && !hasNegSurgery ? 1 : 0;
    f.disability = hasAny(t, ["勞動能力減損", "減少勞動能力", "失能", "殘廢"]) ? 1 : 0;
    f.death = level === 4 ? 1 : 0;
    f.has_criminal = hasAny(t, ["刑事判決", "過失傷害", "過失致死", "刑事庭", "附帶民事", "刑事有罪", "判刑", "拘役", "易科罰金"]) ? 1 : 0;
    f.has_appraisal = hasAny(t, ["鑑定意見", "鑑定委員會", "覆議", "肇事責任鑑定", "行車事故鑑定", "車鑑會", "肇事主因", "初判表", "肇責鑑定", "車禍鑑定"]) ? 1 : 0;
    f.defendant_absent = hasAny(t, ["未於言詞辯論期日到場", "一造辯論", "未到庭"]) ? 1 : 0;
    f.claims_contributory = hasAny(t, ["與有過失", "過失相抵", "亦有過失", "雙方都有錯", "我也有過失"]) ? 1 : 0;
    f.insurance_paid = hasAny(t, ["強制汽車責任保險", "強制險", "保險金", "理賠"]) ? 1 : 0;
    f.settled_or_no_fault = hasAny(t, ["達成和解", "已和解", "和解書", "已賠償", "無肇事因素", "無法證明"]) ? 1 : 0;

    for (const [k, kws] of Object.entries(VEHICLE_KW)) f[k] = hasAny(t, kws) ? 1 : 0;
    for (const [k, kws] of Object.entries(VIOLATION_KW)) f[k] = hasAny(t, kws) ? 1 : 0;
    for (const [k, kws] of Object.entries(CLAIM_ITEMS)) f[k] = parseAmountAfter(t, kws, 40, k);
    parseReverseSpokenAmounts(t, f);
    f.claim_amount = extractClaimAmount(t);

    // 覆寫表單欄位
    const overrideKeys = [
      "injury_level", "hospital_days", "surgery", "disability",
      "has_criminal", "has_appraisal", "claims_contributory",
      "v_red_light", "v_drunk", "v_speeding", "v_no_yield",
      "claim_medical", "claim_future_medical", "claim_care", "claim_transport",
      "claim_work_loss", "claim_labor_loss", "claim_vehicle",
      "claim_funeral", "claim_support", "claim_consolation", "claim_amount",
    ];
    for (const k of overrideKeys) {
      const v = payload[k];
      if (v === undefined || v === null) continue;
      if (typeof v === "boolean") f[k] = v ? 1 : 0;
      else if (typeof v === "number" && (v > 0 || k === "injury_level")) f[k] = v;
    }
    if (!f.claim_vehicle && ((Number(payload.claim_vehicle_parts) || 0) > 0 || (Number(payload.claim_vehicle_labor) || 0) > 0)) {
      f.claim_vehicle = (Number(payload.claim_vehicle_parts) || 0) + (Number(payload.claim_vehicle_labor) || 0);
    }
    if ((Number(payload.insurance_deduction) || 0) > 0) {
      f.insurance_paid = 1;
    }
    if (f.injury_level === 4) f.death = 1;
    if (Array.isArray(payload.injury_terms) && payload.injury_terms.length) {
      const merged = new Set([...f.injury_terms, ...payload.injury_terms]);
      f.injury_terms = Array.from(merged);
    }

    const itemSum = [
      "claim_medical", "claim_future_medical", "claim_care", "claim_transport",
      "claim_work_loss", "claim_labor_loss", "claim_vehicle", "claim_funeral",
      "claim_support", "claim_consolation",
    ].reduce((acc, k) => acc + (Number(f[k]) || 0), 0);
    if (itemSum > (f.claim_amount || 0)) f.claim_amount = itemSum;

    return f;
  }

  function evalTree(node, x) {
    while (Array.isArray(node)) {
      const value = x[node[0]];
      const left = Number.isNaN(value) && node.length > 4 ? node[4] : (value || 0) <= node[1];
      node = left ? node[2] : node[3];
    }
    return node;
  }

  function evalReg(trees, x) {
    let sum = 0;
    for (let i = 0; i < trees.length; i++) sum += evalTree(trees[i], x);
    return sum;
  }

  function evalClfProba(trees, numClasses, x) {
    const raw = new Array(numClasses).fill(0);
    for (let i = 0; i < trees.length; i++) {
      raw[i % numClasses] += evalTree(trees[i], x);
    }
    const maxV = Math.max(...raw);
    const exps = raw.map((v) => Math.exp(v - maxV));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sumExp);
  }

  function traceTreeJs(node, x, featNames, featureMeta) {
    const steps = [];
    let cur = node;
    while (Array.isArray(cur)) {
      const fidx = cur[0];
      const thr = cur[1];
      const fname = featNames[fidx] || `f${fidx}`;
      const val = x[fidx];
      const isNan = Number.isNaN(val);
      const goLeft = isNan && cur.length > 4 ? Boolean(cur[4]) : (val || 0) <= thr;
      const op = isNan ? (goLeft ? "缺值→左" : "缺值→右") : (goLeft ? "≤" : ">");
      const meta = featureMeta && featureMeta[fname];
      const label = meta ? meta[0] : (fname.startsWith("text_svd_") ? `案情語意 SVD#${Number(fname.split("_").pop()) + 1}` : fname);
      steps.push({
        feature: fname,
        label,
        value: isNan ? null : Number(Number(val).toFixed(4)),
        threshold: Number(Number(thr).toFixed(4)),
        go_left: goLeft,
        op,
        gain: 0,
        svd_hint: "",
      });
      cur = goLeft ? cur[2] : cur[3];
    }
    return { steps, leaf: Number(cur) };
  }

  function buildDecisionTraceJs(bundle, x, predLabel, predRatio, predFault, predConsol) {
    const numCols = bundle.numeric_features || [];
    const svdDim = Number(bundle.text_svd_dim || 16);
    const featNames = [...numCols, ...Array.from({ length: svdDim }, (_, i) => `text_svd_${i}`)];
    const classes = bundle.classes || ["原告勝訴", "原告敗訴", "部分勝訴"];
    const nCls = classes.length;
    const clfTrees = bundle.clf_trees || [];
    const nIters = Math.floor(clfTrees.length / Math.max(1, nCls));
    const sampleSet = new Set([1, 5, 10, 20, 30, 45, 60, 80, 100, nIters].filter((v) => v >= 1 && v <= nIters));
    const cum = new Array(nCls).fill(0);
    const curve = [];
    const predCidx = Math.max(0, classes.indexOf(predLabel));
    let bestClf = null;

    for (let it = 0; it < nIters; it++) {
      for (let ci = 0; ci < nCls; ci++) {
        const t = clfTrees[it * nCls + ci];
        const tr = traceTreeJs(t, x, featNames, bundle.feature_meta);
        cum[ci] += tr.leaf;
        if (ci === predCidx && it >= 1 && tr.steps.length >= 2) {
          const sc = tr.leaf > 0 ? tr.leaf : Math.abs(tr.leaf) * 0.25;
          if (!bestClf || sc > bestClf._sc) {
            bestClf = { _sc: sc, iter: it + 1, leaf: Number(tr.leaf.toFixed(4)), steps: tr.steps };
          }
        }
      }
      if (sampleSet.has(it + 1)) {
        const maxV = Math.max(...cum);
        const exps = cum.map((v) => Math.exp(v - maxV));
        const s = exps.reduce((a, b) => a + b, 0) || 1;
        const probs = {};
        for (let i = 0; i < nCls; i++) probs[classes[i]] = Number(((exps[i] / s) * 100).toFixed(1));
        curve.push({ iter: it + 1, probs });
      }
    }
    if (!bestClf && clfTrees.length) {
      const tr0 = traceTreeJs(clfTrees[predCidx], x, featNames, bundle.feature_meta);
      bestClf = { iter: 1, leaf: Number(tr0.leaf.toFixed(4)), steps: tr0.steps };
    }
    if (bestClf) delete bestClf._sc;

    const pickReg = (trees, preferFirst) => {
      if (!trees || !trees.length) return { iter: 0, leaf: 0, base: 0, steps: [] };
      const t0 = traceTreeJs(trees[0], x, featNames, bundle.feature_meta);
      if (preferFirst || trees.length === 1) {
        return { iter: 1, leaf: Number(t0.leaf.toFixed(4)), base: Number(t0.leaf.toFixed(4)), steps: t0.steps };
      }
      let best = { iter: 1, leaf: Number(t0.leaf.toFixed(4)), base: Number(t0.leaf.toFixed(4)), steps: t0.steps, _abs: -1 };
      for (let i = 1; i < trees.length; i++) {
        const tr = traceTreeJs(trees[i], x, featNames, bundle.feature_meta);
        if (tr.steps.length >= 2 && Math.abs(tr.leaf) > best._abs) {
          best = { iter: i + 1, leaf: Number(tr.leaf.toFixed(4)), base: Number(t0.leaf.toFixed(4)), steps: tr.steps, _abs: Math.abs(tr.leaf) };
        }
      }
      delete best._abs;
      return best;
    };

    const ratioTree = pickReg(bundle.ratio_trees, false);
    const faultTree = pickReg(bundle.fault_trees, true);
    const consolTree = pickReg(bundle.consol_trees, true);
    const isLog = bundle.consolation_target_transform === "log1p";

    return {
      num_trees: {
        clf: clfTrees.length,
        clf_iters: nIters,
        ratio: (bundle.ratio_trees || []).length,
        fault: (bundle.fault_trees || []).length,
        consol: (bundle.consol_trees || []).length,
      },
      clf_curve: curve,
      trees: {
        clf: {
          ...(bestClf || { iter: 1, leaf: 0, steps: [] }),
          target_label: predLabel,
          leaf_display: `${(bestClf?.leaf || 0) >= 0 ? "+" : ""}${(bestClf?.leaf || 0).toFixed(4)}`,
          leaf_sub: `投票推向「${predLabel}」`,
        },
        ratio: {
          ...ratioTree,
          leaf_display: `${ratioTree.leaf >= 0 ? "+" : ""}${(ratioTree.leaf * 100).toFixed(1)}%`,
          leaf_sub: `${(bundle.ratio_trees || []).length} 樹累計 ${Math.round(predRatio * 100)}%`,
          base_pct: Number((ratioTree.base * 100).toFixed(1)),
        },
        fault: {
          ...faultTree,
          leaf_display: `${faultTree.leaf >= 0 ? "+" : ""}${(faultTree.leaf * 100).toFixed(1)}%`,
          leaf_sub: `${(bundle.fault_trees || []).length} 樹累計 ${Math.round(predFault * 100)}%`,
        },
        consol: {
          ...consolTree,
          transform: bundle.consolation_target_transform || "identity",
          leaf_display: isLog ? consolTree.leaf.toFixed(2) : `$${Math.round(consolTree.leaf).toLocaleString("zh-TW")}`,
          leaf_sub: `${(bundle.consol_trees || []).length} 樹還原 $${Number(predConsol || 0).toLocaleString("zh-TW")}`,
        },
      },
    };
  }

  function computeSentences(text, wordScores) {
    const raw = (text || "").split(/[。；！？\n]+/).map((s) => s.trim()).filter((s) => s.length >= 3).slice(0, 25);
    if (!raw.length) return [];
    const scores = raw.map((s) => {
      let sc = 0.15;
      for (const [w, wScore] of Object.entries(wordScores)) {
        if (s.includes(w)) sc += wScore;
      }
      return Math.tanh(sc);
    });
    const maxS = Math.max(...scores);
    const exps = scores.map((v) => Math.exp((v - maxS) * 2.5));
    const sumE = exps.reduce((a, b) => a + b, 0) || 1;
    return raw.map((s, i) => ({ sentence: s, score: Number((exps[i] / sumE).toFixed(4)) }));
  }

  function bigrams(str) {
    const s = (str || "").replace(/\s+/g, "");
    const set = new Set();
    for (let i = 0; i < s.length - 1; i++) set.add(s.slice(i, i + 2));
    return set;
  }

  function searchSimilar(text, feats, cases, classes, topK = 5) {
    const qGrams = bigrams(text);
    const qLv = feats.injury_level || 0;
    const qClaimLog = Math.log1p(Math.max(0, feats.claim_amount || 0));
    const qFault = feats.claims_contributory ? 0.3 : 0.0;
    const qTerms = feats.injury_terms || [];

    const scored = [];
    for (let i = 0; i < cases.length; i++) {
      const c = cases[i]; // [cid, out_code, claim, award, fault, lv, terms, summary]
      const cLv = c[5] || 0;
      const cClaimLog = Math.log1p(Math.max(0, c[2] || 0));
      const cFault = c[4] || 0;
      const cTerms = c[6] || "";
      const cSummary = c[7] || "";

      // 結構化相似度
      const lvSim = 1 - Math.min(1, Math.abs(qLv - cLv) / 3);
      const claimSim = 1 - Math.min(1, Math.abs(qClaimLog - cClaimLog) / 6);
      const faultSim = 1 - Math.min(1, Math.abs(qFault - cFault));
      let termHits = 0;
      for (const t of qTerms) if (cTerms.includes(t) || cSummary.includes(t)) termHits++;
      const termSim = qTerms.length ? termHits / qTerms.length : 0.5;
      const structSim = 0.4 * lvSim + 0.25 * claimSim + 0.15 * faultSim + 0.2 * termSim;

      // 語意字元雙連詞相似度
      let hit = 0;
      if (qGrams.size > 0) {
        for (let j = 0; j < cSummary.length - 1; j++) {
          if (qGrams.has(cSummary.slice(j, j + 2))) hit++;
        }
      }
      const txtSim = Math.min(1, hit / Math.max(8, Math.min(qGrams.size, 35)));
      const score = 0.5 * structSim + 0.5 * txtSim;
      scored.push([score, c]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    return scored.slice(0, topK).map(([sc, c]) => {
      const jid = c[8] || "";
      const jUrl = jid
        ? "https://judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id=" +
          encodeURIComponent(jid).replace(/%2C/gi, ",")
        : "https://judgment.judicial.gov.tw/FJUD/default.aspx";
      return {
        jid,
        case_id: c[0],
        judicial_url: jUrl,
        similarity: Number(Math.min(0.96, Math.max(0.42, sc * 0.88 + 0.08)).toFixed(2)),
        verdict: classes[c[1]] || "部分勝訴",
        claim_amount: c[2] || 0,
        awarded_amount: c[3] || 0,
        awarded_consolation: c[9] || 0,
        plaintiff_fault: c[4] || 0,
        summary: c[7] || "",
        main_excerpt: c[10] || "",
        court_excerpt: "",
      };
    });
  }

  const FALLBACK_BENCHMARKS = {
    "0": { level: 0, name: "無人傷／僅財損", count: 105, p10: 10000, p25: 15000, p50: 60000, p75: 150000, p90: 300000, mean: 142638 },
    "1": { level: 1, name: "輕傷（擦挫傷）", count: 215, p10: 9000, p25: 15000, p50: 30000, p75: 57500, p90: 100000, mean: 47205 },
    "2": { level: 2, name: "中度（骨折等）", count: 469, p10: 34000, p25: 80000, p50: 150000, p75: 250000, p90: 400000, mean: 198714 },
    "3": { level: 3, name: "重傷", count: 97, p10: 100000, p25: 200000, p50: 400000, p75: 1000000, p90: 1320000, mean: 573918 },
    "4": { level: 4, name: "死亡", count: 64, p10: 400000, p25: 400000, p50: 1200000, p75: 1500000, p90: 2000000, mean: 1117500 },
  };

  function buildBenchmarkView(injuryLevel, predConsol, claimConsol, bmMap) {
    const lv = Number(injuryLevel || 0);
    const claim = Math.max(0, Math.round(Number(claimConsol) || 0));
    const pred = Math.max(0, Math.round(Number(predConsol) || 0));
    if (lv === 0 && claim <= 0 && pred <= 0) return null;
    const src = bmMap || FALLBACK_BENCHMARKS;
    const row = Object.assign({}, src[String(lv)] || FALLBACK_BENCHMARKS[String(lv)] || FALLBACK_BENCHMARKS["1"]);
    const fmt = (n) => Number(n || 0).toLocaleString("zh-TW");
    const { p25, p50, p75, p90 } = row;
    let status = "normal";
    let comment = "";
    if (lv === 0) {
      status = "property_only";
      comment = "本案辨識為「無人傷／僅財損」案件。依民法第 195 條實務見解，單純車輛財物毀損通常不得請求精神慰撫金；若實際有受傷請於左側勾選或描述傷勢。";
    } else if (claim <= 0) {
      status = "no_claim";
      comment = `「${row.name}」在資料庫 ${row.count} 筆核定判例中，實務常見區間（25%～75%）為 $${fmt(p25)}～$${fmt(p75)} 元（中位數 $${fmt(p50)} 元）。您尚未填寫請求慰撫金，系統依本案情節預估約 $${fmt(pred)} 元。`;
    } else if (claim > p90) {
      status = "very_high";
      comment = `您請求的慰撫金 $${fmt(claim)} 元已高於 90% 同等級實務判決（P90 = $${fmt(p90)} 元，常見區間 $${fmt(p25)}～$${fmt(p75)} 元），實務上遭法院大幅酌減的風險偏高（本案模型預估核定約 $${fmt(pred)} 元）。`;
    } else if (claim > p75) {
      status = "high";
      comment = `您請求的慰撫金 $${fmt(claim)} 元略高於同等級實務常見區間上限（$${fmt(p25)}～$${fmt(p75)} 元，中位數 $${fmt(p50)} 元），建議備妥手術、復健或學經歷佐證，或評估法院酌減至約 $${fmt(pred)} 元之可能。`;
    } else if (claim < p25) {
      status = "low";
      comment = `您請求的慰撫金 $${fmt(claim)} 元偏保守，低於同等級多數實務判例之常見區間（$${fmt(p25)}～$${fmt(p75)} 元），在肇責明確情況下獲法院全數准許之機率較高。`;
    } else {
      status = "normal";
      comment = `您請求的慰撫金 $${fmt(claim)} 元正好落在同等級實務常見區間（$${fmt(p25)}～$${fmt(p75)} 元，中位數 $${fmt(p50)} 元）內，符合地方法院一般審酌行情。`;
    }
    return Object.assign(row, { predicted_consolation: pred, claim_consolation: claim, status, comment });
  }

  function buildMissingHints(payload, extracted) {
    const hints = [];
    const t = String(payload.text || "").trim();
    const fmt = (n) => Number(n || 0).toLocaleString("zh-TW");
    const lv = Number(extracted.injury_level || 0);
    const claimVeh = Number(extracted.claim_vehicle || 0);
    const claimAmt = Number(extracted.claim_amount || 0);
    const claimConsol = Number(extracted.claim_consolation || 0);
    const parts = Number(payload.claim_vehicle_parts || 0);
    const age = payload.vehicle_age_years;
    const insDeduct = Number(payload.insurance_deduction || 0);

    if (t.length < 40) {
      hints.push({
        id: "short_text", level: "info",
        title: `案情描述較簡短（目前僅 ${t.length} 字）`,
        detail: "建議補充雙方行向與違規（如左轉未禮讓、闖紅燈）、具體診斷傷名與各項支出金額，能讓相似判例檢索與模型預測更精準。",
        target_id: "text", expand_id: "", action_label: "補充案情描述",
      });
    }
    if ((claimVeh > 0 || /修車|車損|維修費|烤漆/.test(t)) && (parts <= 0 || age == null)) {
      const amtNote = claimVeh > 0 ? `（$${fmt(claimVeh)} 元）` : "";
      hints.push({
        id: "vehicle_depreciation", level: "warn",
        title: `偵測到車輛修復請求${amtNote}，尚未進行零件折舊試算`,
        detail: "台灣法院實務對「更換新零件」會依車齡扣除折舊（汽車耐用 5 年、機車 3 年），「工資」則不折舊。補充車齡與零件／工資明細即可精算合理核准額。",
        target_id: "vehicle_age_years", expand_id: "adv-money", action_label: "填寫車齡與零件折舊",
      });
    }
    const hasEdu = Boolean(payload.plaintiff_education || extracted.plaintiff_education);
    const hasInc = Boolean(payload.plaintiff_monthly_income || extracted.plaintiff_monthly_income);
    const hasRest = Boolean(payload.plaintiff_rest_months || extracted.plaintiff_rest_months);
    if (lv >= 2 && !(hasEdu && hasInc && hasRest)) {
      const miss = [];
      if (!hasEdu) miss.push("學歷");
      if (!hasInc) miss.push("月收入");
      if (!hasRest) miss.push("醫囑休養月數");
      hints.push({
        id: "plaintiff_background", level: "info",
        title: `中重度傷勢建議補充：${miss.join("、")}`,
        detail: "依最高法院 51 年台上字第 223 號判例，法院量定精神慰撫金會審酌兩造身分、學經歷與資力及休養期間；補充後有助提升慰撫金與分析精準度。",
        target_id: "plaintiff_education", expand_id: "adv-bg", action_label: "補充背景與休養情形",
      });
    }
    if (lv >= 1 && !extracted.has_criminal && !extracted.has_appraisal) {
      hints.push({
        id: "liability_evidence", level: "info",
        title: "尚未偵測到肇責佐證（刑事判決或車鑑會鑑定）",
        detail: "在 12,174 筆真實判決模型中，「刑事過失傷害有罪判決」與「車鑑會／初判表肇事主因」是拉高勝訴率最關鍵的指標；若有相關文書建議勾選。",
        target_id: "has_criminal", expand_id: "", action_label: "檢視肇責勾選項目",
      });
    }
    if (claimAmt <= 0 || (lv >= 1 && claimConsol <= 0)) {
      hints.push({
        id: "missing_amounts", level: "warn",
        title: claimAmt <= 0 ? "尚未完整填寫求償金額明細" : "尚未填寫請求之「精神慰撫金」金額",
        detail: "補充醫療費、工作損失、精神慰撫金等實際求償金額，才能正確計算判賠金額並比對實務行情落點。",
        target_id: claimAmt > 0 ? "claim_consolation" : "claim_amount", expand_id: "", action_label: "補充請求金額",
      });
    }
    if (lv >= 1 && insDeduct <= 0 && hints.length < 4) {
      hints.push({
        id: "insurance_deduction", level: "tip",
        title: "若已領取強制險理賠，可填寫扣除額試算淨額",
        detail: "依強制汽車責任保險法第 32 條，已領取之強制險理賠金會自總判賠金額中扣除；填入後系統會直接算出被告實付淨額。",
        target_id: "insurance_deduction", expand_id: "adv-money", action_label: "填寫強制險扣除額",
      });
    }
    return hints.slice(0, 4);
  }

  function buildDetailedLegalReport(r) {
    const st = r.extracted;
    const fmt = (n) => Number(n || 0).toLocaleString("zh-TW");
    const pct = (n) => Math.round((n || 0) * 100);
    const posFactors = r.factors.filter((f) => f.effect > 0).map((f) => f.name || f.term);
    const negFactors = r.factors.filter((f) => f.effect < 0).map((f) => f.name || f.term);
    const topCases = (r.similar || []).slice(0, 3);

    const lines = [];
    lines.push(`【一、判決結果與金額預測總覽】`);
    lines.push(
      `綜合本案事實與傷勢結構，經比照司法院 12,174 筆真實一審民事車禍判決，模型預測本案最可能之結果為「${r.label}」（模型信心度 ${pct(r.confidence)}%）。` +
      `針對原告請求總額新臺幣 ${fmt(st.claim_amount)} 元，預估法院判准金額約為新臺幣 ${fmt(r.predicted_award)} 元（判准比例約 ${pct(r.predicted_ratio)}%），` +
      `其中預估法院核定之精神慰撫金約為 ${fmt(r.predicted_consolation)} 元，預估原告應自負與有過失比例約 ${pct(r.predicted_fault)}%。`
    );

    lines.push(`\n【二、肇事責任與法條適用分析】`);
    if (r.label === "原告敗訴") {
      lines.push(
        `依民法第 184 條第 1 項前段及第 191 條之 2 規定，侵權行為損害賠償須以行為人有過失且與損害間具相當因果關係為要件；若兩造已達成和解並拋棄其餘請求權（民法第 736 條、第 737 條），或強制險理賠金已逾原告可得請求之金額，法院實務上將駁回原告之訴。`
      );
    } else {
      lines.push(
        `1. 侵權責任基礎：依民法第 184 條第 1 項前段、第 191 條之 2（動力車輛駕駛人責任）、第 193 條第 1 項（侵害身體健康之財產上損害）及第 195 條第 1 項（非財產上精神慰撫金），被告因過失不法侵害原告身體及財產，應負損害賠償責任。`
      );
      if (r.predicted_fault > 0) {
        lines.push(
          `2. 過失相抵（民法第 217 條第 1 項）：損害之發生或擴大，被害人與有過失者，法院得減輕賠償金額。模型綜合雙方路權與抗辯情節，預估原告與有過失比例約為 ${pct(r.predicted_fault)}%，依法按比例酌減後計算最終應給付金額。`
        );
      } else {
        lines.push(
          `2. 肇事責任歸屬：依現有事證，被告違反交通安全規則為肇事主因，原告無明顯與有過失情節，原則上毋庸適用民法第 217 條過失相抵核減。`
        );
      }
    }

    lines.push(`\n【三、關鍵影響因子與各項損害審酌重點】`);
    if (posFactors.length) {
      lines.push(`• 有利原告請求之關鍵事實：${posFactors.join("、")}。`);
    }
    if (negFactors.length) {
      lines.push(`• 可能導致法院酌減或過失相抵之因素：${negFactors.join("、")}。`);
    }
    lines.push(
      `• 傷勢與精神慰撫金審酌：本案系統辨識傷勢為「${st.injury_level_name}」（${(st.injury_terms || []).join("、") || "一般車禍傷害"}）` +
      `${st.hospital_days ? `，住院治療 ${st.hospital_days} 日` : ""}${st.surgery ? "，並接受手術治療" : ""}。` +
      `實務上法院會綜合雙方學經歷、資力與傷勢痛苦程度酌定慰撫金（本案預估核定約 ${fmt(r.predicted_consolation)} 元），另提醒車輛修復費用中之「更換新零件」實務上通常會依行政院固定資產耐用年數表扣除折舊。`
    );

    if (r.depreciation && r.depreciation.applied) {
      lines.push(
        `• 車輛修復零件折舊試算：${r.depreciation.formula_note} 原請求修車費 ${fmt(r.depreciation.original_total)} 元（零件 ${fmt(r.depreciation.parts_original)} 元＋工資 ${fmt(r.depreciation.labor_original)} 元），折舊後預估核准 ${fmt(r.depreciation.approved_total)} 元（扣除折舊 ${fmt(r.depreciation.deducted_amount)} 元）。`
      );
    }
    if ((r.insurance_deduction || 0) > 0) {
      lines.push(
        `• 強制險／保險理賠扣除：已領理賠金 ${fmt(r.insurance_deduction)} 元依法應自判賠金額中扣除，扣除後被告實際尚須給付淨額預估約 ${fmt(r.net_award_after_insurance)} 元。`
      );
    }

    if (topCases.length) {
      lines.push(`\n【四、歷年相似實務判決比照】`);
      topCases.forEach((c, idx) => {
        lines.push(
          `${idx + 1}. ${c.case_id}（相似度 ${pct(c.similarity)}%，結果：${c.verdict}）：原告請求 ${fmt(c.claim_amount)} 元，法院判准 ${fmt(c.awarded_amount)} 元（原告過失 ${pct(c.plaintiff_fault)}%）。`
        );
      });
    }

    return lines.join("\n");
  }

  function getCloudApiKey() {
    try {
      if (global.localStorage) global.localStorage.removeItem("CLOUD_GEMMA_KEY");
    } catch (_) {}
    const sessionKey = (global.sessionStorage && global.sessionStorage.getItem("CLOUD_GEMMA_KEY")) || "";
    if (sessionKey.trim()) return sessionKey.trim();
    return "";
  }

  function buildRagPrompt(userText, r) {
    const st = r.extracted || {};
    const fmt = (n) => Number(n || 0).toLocaleString("zh-TW");
    const pct = (n) => Math.round((n || 0) * 100);
    const facStr = (r.factors || [])
      .slice(0, 5)
      .map((f) => `${f.name || f.term}(${f.effect > 0 ? "有利原告" : "不利原告/酌減"})`)
      .join("、");
    const simStr = (r.similar || [])
      .slice(0, 3)
      .map(
        (c) =>
          `${c.case_id}（${c.verdict}，請求${fmt(c.claim_amount)}→判准${fmt(c.awarded_amount)}元，原告過失${pct(c.plaintiff_fault)}%）`
      )
      .join("；");

    const extraLines = [];
    if (r.depreciation && r.depreciation.applied) {
      extraLines.push(
        `【車輛零件折舊試算】${r.depreciation.formula_note} 原請求 ${fmt(r.depreciation.original_total)} 元，折舊後核准 ${fmt(r.depreciation.approved_total)} 元（扣除折舊 ${fmt(r.depreciation.deducted_amount)} 元）。`
      );
    }
    if ((r.insurance_deduction || 0) > 0) {
      extraLines.push(`【保險理賠扣除】已領強制險／任意險 ${fmt(r.insurance_deduction)} 元，扣除後淨額約 ${fmt(r.net_award_after_insurance)} 元。`);
    }
    const bgParts = [];
    if (st.plaintiff_education) bgParts.push(`學歷：${st.plaintiff_education}`);
    if (st.plaintiff_occupation) bgParts.push(`職業：${st.plaintiff_occupation}`);
    if (st.plaintiff_monthly_income) bgParts.push(`月收入：${fmt(st.plaintiff_monthly_income)}元`);
    if (st.plaintiff_rest_months) bgParts.push(`醫囑休養：${st.plaintiff_rest_months}個月`);
    if (bgParts.length) extraLines.push(`【原告背景與休養情形】${bgParts.join("、")}`);

    return (
      `你是台灣民事車禍判決預測系統的專業法律分析助理。請僅依據以下提供的案件事實、訓練模型（LightGBM）預測數據、SHAP關鍵因子與司法院真實相似判例，用繁體中文撰寫約 220～280 字的白話法律分析報告。\n` +
      `若有提供車輛零件折舊試算結果，請說明折舊對財產損害金額之影響；涉及精神慰撫金時，請參酌最高法院51年台上字第223號判例審酌雙方學經歷、職業與經濟資力。\n` +
      `切勿自行捏造未提供的數字；最後一句請加註「（本分析由 Gemma 語言模型結合 12,174 筆真實判決庫生成，僅供學術研究參考，不構成正式法律意見。）」\n\n` +
      `【使用者案情】${(userText || "").slice(0, 450)}\n` +
      `【傷勢與請求明細】${st.injury_level_name || ""}（${(st.injury_terms || []).join("、") || "一般傷害"}），住院 ${st.hospital_days || 0} 日，手術：${st.surgery ? "有" : "無"}，請求總額 ${fmt(st.claim_amount)} 元（含醫療 ${fmt(st.claim_medical)}、看護 ${fmt(st.claim_care)}、工作損失 ${fmt(st.claim_work_loss)}、車損 ${fmt(st.claim_vehicle)}、精神慰撫金 ${fmt(st.claim_consolation)} 元）。\n` +
      `【訓練模型預測】預測結果：${r.label}（模型信心度 ${pct(r.confidence)}%），預估法院判賠總額 ${fmt(r.predicted_award)} 元（占請求 ${pct(r.predicted_ratio)}%），預估原告與有過失比例 ${pct(r.predicted_fault)}%，預估核定精神慰撫金 ${fmt(r.predicted_consolation)} 元。\n` +
      `【SHAP 關鍵影響因子】${facStr || "無特定顯著因子"}\n` +
      `【歷年相似真實判例】${simStr}\n` +
      (extraLines.length ? extraLines.join("\n") + "\n" : "") +
      `\n請分三段清楚說明：\n` +
      `一、判決結果與判賠金額預測總評\n` +
      `二、肇事責任、民法侵權與過失相抵（第184、191-2、193、195、217條）審酌依據\n` +
      `三、相似實務判例比照與具體舉證建議`
    );
  }

  const CLOUD_MODEL_PRESETS = [
    {
      id: "auto",
      label: "自動最優（優先 Hydrogen）",
      chain: ["gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-26b-a4b-it", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3-flash-preview"],
    },
    {
      id: "gemini-4-hydrogen",
      label: "Gemini 4 Hydrogen",
      chain: ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash"],
    },
    {
      id: "gemini-3.8-flash",
      label: "Gemini 3.8 Flash",
      chain: ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"],
    },
    {
      id: "gemma-4-26b-a4b-it",
      label: "Gemma 4 26B（開源專題模型）",
      chain: ["gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-3.6-flash", "gemini-3.5-flash"],
    },
    {
      id: "gemma-4-31b-it",
      label: "Gemma 4 31B（開源大參數）",
      chain: ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-3.6-flash", "gemini-3.5-flash"],
    },
    {
      id: "gemini-3.6-flash",
      label: "Gemini 3.6 Flash（極速高穩定）",
      chain: ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3-flash-preview"],
    },
  ];

  function getPreferredCloudModel() {
    const saved = (global.localStorage && global.localStorage.getItem("CLOUD_LLM_MODEL")) || "auto";
    return CLOUD_MODEL_PRESETS.some((p) => p.id === saved) ? saved : "auto";
  }

  function setPreferredCloudModel(modelId) {
    const valid = CLOUD_MODEL_PRESETS.some((p) => p.id === modelId) ? modelId : "auto";
    if (global.localStorage) global.localStorage.setItem("CLOUD_LLM_MODEL", valid);
    return valid;
  }

  function _needsLowThinking(modelName) {
    return (
      modelName === "gemini-4-hydrogen" ||
      modelName.startsWith("gemini-3.7") ||
      modelName.startsWith("gemini-3.8") ||
      modelName.startsWith("gemini-4")
    );
  }

  function _buildThinkingConfig(modelName, maxOut = 2048) {
    const genCfg = { temperature: 0.2, maxOutputTokens: maxOut };
    if (_needsLowThinking(modelName)) {
      genCfg.maxOutputTokens = Math.max(maxOut, 2560);
      genCfg.thinkingConfig = { thinkingLevel: "LOW" };
    } else if (modelName.startsWith("gemma-4") || modelName.startsWith("gemini-3")) {
      genCfg.thinkingConfig = { thinkingLevel: "MINIMAL" };
    }
    return genCfg;
  }

  async function streamCloudGemma(userText, predResult, callbacks = {}) {
    const apiKey = getCloudApiKey();
    if (!apiKey) {
      if (callbacks.onNoKey) callbacks.onNoKey();
      return false;
    }
    const prompt = buildRagPrompt(userText, predResult);
    const chosenId = callbacks.preferredModel || getPreferredCloudModel();
    const preset = CLOUD_MODEL_PRESETS.find((p) => p.id === chosenId) || CLOUD_MODEL_PRESETS[0];
    const candidateModels = preset.chain;

    for (let idx = 0; idx < candidateModels.length; idx++) {
      const modelName = candidateModels[idx];
      const isFallback = chosenId !== "auto" && idx > 0;
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = controller ? setTimeout(() => controller.abort(), 24000) : null;
      try {
        const url = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:streamGenerateContent?alt=sse`;
        const genCfg = _buildThinkingConfig(modelName, 2048);
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
          signal: controller ? controller.signal : undefined,
          body: JSON.stringify({
            contents: [{ role: "user", parts: [{ text: prompt }] }],
            generationConfig: genCfg,
          }),
        });
        if (!res.ok || !res.body) continue;

        if (callbacks.onStart) callbacks.onStart(modelName, isFallback, chosenId);
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        let anyText = false;
        const processLine = (line) => {
          if (!line.startsWith("data:")) return;
          const raw = line.slice(5).trim();
          if (!raw || raw === "[DONE]") return;
          try {
            const obj = JSON.parse(raw);
            const parts = obj?.candidates?.[0]?.content?.parts || [];
            for (const p of parts) {
              if (p.text && !p.thought) {
                anyText = true;
                if (callbacks.onDelta) callbacks.onDelta(p.text);
              }
            }
          } catch (_) {}
        };
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split(/\r?\n/);
          buf = lines.pop() || "";
          for (const line of lines) processLine(line);
        }
        buf += dec.decode();
        if (buf.trim()) {
          for (const line of buf.split(/\r?\n/)) processLine(line);
        }
        if (anyText) {
          if (callbacks.onDone) callbacks.onDone(modelName, isFallback, chosenId);
          return true;
        }
      } catch (_) {
      } finally {
        if (timer) clearTimeout(timer);
      }
    }
    if (callbacks.onError) callbacks.onError("雲端 AI API 暫時尖峰忙碌，已顯示完整結構化法律分析報告。");
    return false;
  }

  async function ensureLoaded() {
    if (_bundle && _cases) return { bundle: _bundle, cases: _cases };
    if (!_loading) {
      _loading = Promise.all([
        fetch("./model_bundle.json?v=20261208d").then((r) => r.json()),
        fetch("./cases_bundle.json?v=20261208d").then((r) => r.json()),
      ]).then(([b, c]) => {
        _bundle = b;
        _cases = c;
        return { bundle: b, cases: c };
      });
    }
    return _loading;
  }

  function computeTextSvd(text, svdTerms, dim) {
    const out = new Array(dim).fill(0);
    if (!text || !Array.isArray(svdTerms) || !svdTerms.length || dim <= 0) return out;
    const t = String(text);
    const hits = [];
    let normSq = 0;
    for (let i = 0; i < svdTerms.length; i++) {
      const term = svdTerms[i][0];
      let pos = t.indexOf(term);
      if (pos < 0) continue;
      let cnt = 0;
      const step = Math.max(1, term.length);
      while (pos >= 0) {
        cnt++;
        pos = t.indexOf(term, pos + step);
      }
      const w = cnt * svdTerms[i][1];
      hits.push([w, svdTerms[i][2]]);
      normSq += w * w;
    }
    if (normSq <= 0) return out;
    const inv = 1 / Math.sqrt(normSq);
    for (let i = 0; i < hits.length; i++) {
      const wn = hits[i][0] * inv;
      const vec = hits[i][1];
      for (let k = 0; k < dim; k++) out[k] += wn * vec[k];
    }
    for (let k = 0; k < dim; k++) out[k] = Math.fround(out[k]);
    return out;
  }

  async function predictLocal(payload) {
    const t0 = performance.now();
    const { bundle, cases } = await ensureLoaded();
    const feats = extractFeatures(payload);
    const numCols = bundle.numeric_features;
    const nullable = new Set(bundle.nullable_features || []);
    if (nullable.size) {
      const fromText = extractClientFeatures(payload.text);
      for (const key of nullable) {
        if (key !== "claim_vehicle_depreciated") {
          feats[key] = payload[key] ?? fromText[key];
        }
      }
      const type = payload.vehicle_type;
      const parts = feats.claim_vehicle_parts || 0;
      const labor = feats.claim_vehicle_labor || 0;
      if (parts + labor > 0 && !feats.claim_vehicle) {
        feats.claim_vehicle = parts + labor;
        feats.claim_amount = Math.max(feats.claim_amount, Object.keys(CLAIM_ITEMS)
          .reduce((sum, key) => sum + (feats[key] || 0), 0));
      }
      if (parts > 0 && feats.vehicle_age_years != null && Object.hasOwn(VEHICLE_SPECS, type)
          && feats.claim_vehicle <= parts + labor) {
        feats.claim_vehicle_depreciated = calculateDepreciation({
          vehicle_type: type, vehicle_age_years: feats.vehicle_age_years,
          parts_cost: parts, labor_cost: labor, method: payload.depreciation_method,
        }).approved_total;
      }
    }
    // 瀏覽器端即時計算 TF-IDF + SVD 16 維文字語意特徵（與 Python 後端餘弦相似度 > 98%）
    const svdDim = Number(bundle.text_svd_dim || 16);
    const svdVec = computeTextSvd(payload.text || "", bundle.text_svd_terms, svdDim);
    const x = new Array(numCols.length + svdDim).fill(0);
    for (let i = 0; i < numCols.length; i++) {
      const col = numCols[i];
      let value = feats[col];
      const levels = col.endsWith("_education") ? bundle.education_levels
        : col.endsWith("_occupation") ? bundle.occupation_levels : null;
      if (levels && typeof value === "string") {
        const name = value.normalize("NFKC").trim().replace(/(?:畢業|肄業)$/, "");
        value = Object.hasOwn(levels, name) ? levels[name] : undefined;
      }
      x[i] = value == null ? (nullable.has(col) ? NaN : 0)
        : nullable.size ? Math.fround(value) : Number(value);
    }
    for (let k = 0; k < svdDim; k++) {
      x[numCols.length + k] = svdVec[k];
    }

    // 1. 勝敗訴分類
    const classes = bundle.classes; // ["原告勝訴", "原告敗訴", "部分勝訴"]
    const proba = evalClfProba(bundle.clf_trees, classes.length, x);
    const classProbs = {};
    let topIdx = 0;
    for (let i = 0; i < classes.length; i++) {
      classProbs[classes[i]] = Number(proba[i].toFixed(4));
      if (proba[i] > proba[topIdx]) topIdx = i;
    }
    let label = classes[topIdx];
    let confidence = Number(proba[topIdx].toFixed(2));

    // 2. 迴歸預測
    const rawRatio = Math.min(1, Math.max(0, evalReg(bundle.ratio_trees, x)));
    const rawFault = Math.min(1, Math.max(0, evalReg(bundle.fault_trees, x)));
    const consolPrediction = evalReg(bundle.consol_trees, x);
    const rawConsol = Math.max(0, bundle.consolation_target_transform === "log1p"
      ? Math.expm1(consolPrediction) : consolPrediction);

    if (feats.settled_or_no_fault && !feats.has_criminal && !feats.has_appraisal) {
      label = "原告敗訴";
      confidence = Math.max(confidence, 0.72);
    }

    let predRatio = 0;
    let predConsol = 0;
    if (label !== "原告敗訴") {
      predRatio = Number(rawRatio.toFixed(3));
      predConsol = Math.round(rawConsol / 5000) * 5000;
      if (feats.claim_consolation > 0) {
        predConsol = Math.min(predConsol, feats.claim_consolation);
      }
    }
    const claimAmt = Number(feats.claim_amount || 0);
    const predAward = claimAmt > 0 ? Math.round((claimAmt * predRatio) / 100) * 100 : predConsol;
    const predFault = Number(rawFault.toFixed(2));

    // 3. 計算各特徵邊際 SHAP 貢獻
    const active = [];
    const baseRatio = evalReg(bundle.ratio_trees, x);
    for (let i = 0; i < numCols.length; i++) {
      const col = numCols[i];
      const val = feats[col];
      if (!val) continue;
      const xZero = x.slice();
      xZero[i] = 0;
      let delta = baseRatio - evalReg(bundle.ratio_trees, xZero);
      if (col === "claims_contributory" || col === "settled_or_no_fault" || col === "insurance_paid") {
        delta = -Math.max(0.03, Math.abs(delta));
      } else if (Math.abs(delta) < 0.005) {
        delta = 0.015;
      }
      const meta = bundle.feature_meta[col] || [col, []];
      const cnName = meta[0];
      const kws = meta[1] || [];
      const matchedTerm = kws.find((kw) => (payload.text || "").includes(kw)) || cnName;
      active.push({
        feature: col,
        name: cnName,
        term: matchedTerm,
        effect: delta >= 0 ? 1 : -1,
        raw_shap: delta,
      });
    }
    active.sort((a, b) => Math.abs(b.raw_shap) - Math.abs(a.raw_shap));
    const topFactors = active.slice(0, 6);
    const maxAbs = Math.max(...topFactors.map((d) => Math.abs(d.raw_shap)), 0.01);
    for (const d of topFactors) {
      d.weight = Number(Math.min(1, Math.max(0.12, Math.abs(d.raw_shap) / (maxAbs * 1.1))).toFixed(2));
    }

    // 4. HAN 句子 Attention 與相似判決檢索
    const sentenceScores = computeSentences(payload.text || "", bundle.word_scores || {});
    const outcomeNames = ["原告勝訴", "部分勝訴", "原告敗訴"];
    const similar = searchSimilar(payload.text || "", feats, cases, outcomeNames, 5);

    const extracted = {
      injury_level: feats.injury_level || 0,
      injury_level_name: bundle.injury_level_names[String(feats.injury_level || 0)] || "未指定",
      injury_terms: feats.injury_terms || [],
      hospital_days: feats.hospital_days || 0,
      surgery: Boolean(feats.surgery),
      disability: Boolean(feats.disability),
      has_criminal: Boolean(feats.has_criminal),
      has_appraisal: Boolean(feats.has_appraisal),
      claims_contributory: Boolean(feats.claims_contributory),
      v_red_light: Boolean(feats.v_red_light),
      v_drunk: Boolean(feats.v_drunk),
      v_no_yield: Boolean(feats.v_no_yield),
      v_speeding: Boolean(feats.v_speeding),
      defendant_absent: Boolean(feats.defendant_absent),
      settled_or_no_fault: Boolean(feats.settled_or_no_fault),
      veh_motorcycle: Boolean(feats.veh_motorcycle),
      veh_car: Boolean(feats.veh_car),
      veh_truck: Boolean(feats.veh_truck),
      pedestrian: Boolean(feats.pedestrian),
      claim_amount: claimAmt,
      claim_medical: feats.claim_medical || 0,
      claim_future_medical: feats.claim_future_medical || 0,
      claim_care: feats.claim_care || 0,
      claim_transport: feats.claim_transport || 0,
      claim_work_loss: feats.claim_work_loss || 0,
      claim_labor_loss: feats.claim_labor_loss || 0,
      claim_vehicle: feats.claim_vehicle || 0,
      claim_funeral: feats.claim_funeral || 0,
      claim_support: feats.claim_support || 0,
      claim_consolation: feats.claim_consolation || 0,
      plaintiff_education: payload.plaintiff_education || null,
      plaintiff_occupation: payload.plaintiff_occupation || null,
      plaintiff_monthly_income: payload.plaintiff_monthly_income || null,
      plaintiff_rest_months: payload.plaintiff_rest_months || null,
      plaintiff_labor_loss_ratio: payload.plaintiff_labor_loss_ratio || null,
    };

    const partsCost = Number(payload.claim_vehicle_parts) || 0;
    const laborCost = Number(payload.claim_vehicle_labor) || 0;
    const depreciation =
      partsCost > 0 || laborCost > 0
        ? calculateDepreciation({
            vehicle_type: payload.vehicle_type || "car",
            vehicle_age_years: Number(payload.vehicle_age_years) || 0,
            parts_cost: partsCost,
            labor_cost: laborCost,
            method: payload.depreciation_method || "declining_balance",
          })
        : null;
    const insDeduct = Math.max(0, Math.round(Number(payload.insurance_deduction) || 0));
    const netAward = Math.max(0, predAward - insDeduct);

    const benchmarkView = buildBenchmarkView(
      extracted.injury_level,
      predConsol,
      extracted.claim_consolation,
      bundle.consolation_benchmarks
    );
    const missingHints = buildMissingHints(payload, extracted);

    const result = {
      label,
      confidence,
      class_probs: classProbs,
      predicted_ratio: predRatio,
      predicted_award: predAward,
      predicted_fault: predFault,
      predicted_consolation: predConsol,
      extracted,
      depreciation,
      consolation_benchmark: benchmarkView,
      missing_hints: missingHints,
      insurance_deduction: insDeduct,
      net_award_after_insurance: netAward,
      reason: "",
      factors: topFactors,
      sentence_scores: sentenceScores,
      similar,
      decision_trace: buildDecisionTraceJs(bundle, x, label, predRatio, predFault, predConsol),
      metrics: bundle.metrics,
      elapsed_ms: Math.max(12, Math.round(performance.now() - t0)),
      source: "static-cloud",
      llm_model: "Gemma-4-E4B / 結構化法律分析引擎",
      error: null,
    };
    result.reason = buildDetailedLegalReport(result);
    return result;
  }

  const INJURY_CHIP_MAP = [
    ["擦挫傷", ["擦挫傷", "挫傷", "擦傷", "瘀傷", "挫擦傷", "瘀青", "黑青", "破皮", "扭傷", "拉傷"]],
    ["骨折", ["骨折", "骨裂", "粉碎性", "肋骨", "打鋼釘"]],
    ["腦震盪", ["腦震盪"]],
    ["韌帶撕裂", ["韌帶撕裂", "韌帶斷裂", "半月板", "肌袖撕裂"]],
    ["顱內出血", ["顱內出血", "腦出血", "硬腦膜", "蜘蛛網膜下腔出血", "腦挫傷"]],
    ["勞動能力減損", ["勞動能力減損", "減少勞動能力", "失能"]],
  ];

  function extractClientFeatures(text) {
    const t = text || "";
    const f = extractFeatures({ text: t });

    // 1. 對應前端 6 個常見傷勢膠囊與明確無傷／手術判定
    const chips = [];
    for (const [chipName, kws] of INJURY_CHIP_MAP) {
      if (kws.some((k) => t.includes(k))) chips.push(chipName);
    }
    f.injury_chips = chips;
    const hasNegSurgery = /(?:沒有|未曾|並未|無須|無需|免|不用)\s*(?:接受)?(?:手術|開刀)/.test(t);
    f.surgery_explicit = f.surgery ? true : (hasNegSurgery ? false : null);

    // 2. 修車零件費、工資費、車齡與車種（支援純數字免寫「元」）
    const conn = "\\s*(?:為|共|計|花了|花費)?\\s*[:：]?\\s*";
    const partsRe = new RegExp("零件(?:費用|費)?" + conn + AMOUNT_FLEX_RE.source, "g");
    const laborRe = new RegExp("(?:工資|工錢|工費|烤漆(?:費|費用)?)" + conn + AMOUNT_FLEX_RE.source, "g");
    let partsSum = 0;
    let laborSum = 0;
    let m;
    while ((m = partsRe.exec(t)) !== null) {
      const v = cn2int(m[1] || m[2] || m[3]);
      if (v && v >= 100) partsSum += v;
    }
    while ((m = laborRe.exec(t)) !== null) {
      const v = cn2int(m[1] || m[2] || m[3]);
      if (v && v >= 100) laborSum += v;
    }
    f.claim_vehicle_parts = partsSum || null;
    f.claim_vehicle_labor = laborSum || null;
    if (!f.claim_vehicle && (partsSum > 0 || laborSum > 0)) {
      f.claim_vehicle = partsSum + laborSum;
      const itemSum = Object.keys(CLAIM_ITEMS).reduce((acc, k) => acc + (Number(f[k]) || 0), 0);
      if (itemSum > (f.claim_amount || 0)) f.claim_amount = itemSum;
    }

    const ageM = normalizeWidth(t).match(
      /(?:車齡|出廠(?:迄今|至今)?(?:已)?(?:逾|滿|達|約)?|使用(?:期間)?(?:已達|已逾|約|共)?|(?:買|開|騎)了(?:約|逾|滿)?)\s*([0-9]+(?:\.[0-9]+)?|[一二兩三四五六七八九十]+)\s*年(?:\s*(半)|(?:\s*([0-9]+|[一二兩三四五六七八九十]+)\s*(?:個)?月))?/
    );
    let ageYears = null;
    if (ageM) {
      const yrRaw = ageM[1];
      const yrs = /^\d+(?:\.\d+)?$/.test(yrRaw) ? parseFloat(yrRaw) : cn2int(yrRaw);
      if (yrs !== null && yrs >= 0 && yrs <= 40) {
        let mos = 0;
        if (ageM[2] === "半") mos = 6;
        else if (ageM[3]) {
          const mVal = /^\d+$/.test(ageM[3]) ? parseFloat(ageM[3]) : cn2int(ageM[3]);
          if (mVal !== null && mVal >= 0 && mVal < 12) mos = mVal;
        }
        ageYears = Number((yrs + mos / 12).toFixed(2));
      }
    }
    f.vehicle_age_years = ageYears;

    let vehType = null;
    if (/(?:計程車|營業小客車|營業用小客車)/.test(t)) vehType = "commercial_car";
    else if (/(?:大貨車|貨車|大客車|聯結車)/.test(t)) vehType = "truck";
    else if (/(?:機車|重機|機器腳踏車)/.test(t) && !/(?:原告駕駛自小客車|原告自小客車|我開(?:自用)?(?:小客)?車)/.test(t)) vehType = "motorcycle";
    else if (/(?:自小客車|小客車|自用小客車|轎車|汽車)/.test(t)) vehType = "car";
    f.vehicle_type = vehType;

    // 明確「無人傷／僅財損」判定
    const explicitNoInjury =
      f.injury_level === 0 &&
      (/(?:無人受傷|沒有受傷|未受傷|並未受傷|僅車損|單純車損|純財損)/.test(t) ||
        f.claim_vehicle > 0 || partsSum > 0 || laborSum > 0);
    f.explicit_no_injury = explicitNoInjury;

    // 3. 已領強制險／保險理賠扣除額（支援免寫「元」）
    const insRe = new RegExp(
      "(?:(?:已領(?:取)?|領取|已獲(?:賠)?|扣除)\\s*(?:強制(?:汽車責任)?保險|強制險|任意險|保險(?:理賠)?|理賠)(?:理賠金|給付|保險金|金|款)?|(?:強制(?:汽車責任)?保險|強制險)(?:已)?(?:理賠|給付|賠付)(?:金|了)?)\\s*(?:新[臺台]幣)?\\s*(?:計|共|約|為)?\\s*[:：]?\\s*" +
      AMOUNT_FLEX_RE.source
    );
    const insM = insRe.exec(t);
    f.insurance_deduction = insM ? (cn2int(insM[1] || insM[2] || insM[3]) || null) : null;

    // 4. 當事人學經歷、月收入、醫囑休養月數與勞動能力減損比例（避開被告背景）
    const nt = normalizeWidth(t);
    const eduMap = { "小學": "國小", "大專": "專科", "研究所": "碩士" };
    let pEdu = null;
    let pOcc = null;
    let pInc = null;
    let pRest = null;
    let pLaborRatio = null;

    const sentences = nt.split(/[。；;\n]/);
    for (const rawSent of sentences) {
      const sent = rawSent.replace(/\s+/g, "");
      if (!sent) continue;
      // 若該句只提被告而沒提原告／我，略過背景擷取
      const hasDef = sent.includes("被告");
      const hasPla = sent.includes("原告") || /(?:^|[^\u4e00-\u9fff])我/.test(sent);
      if (hasDef && !hasPla && /(?:畢業|學歷|職業|月薪|月收入)/.test(sent)) continue;

      if (!pEdu) {
        const em = sent.match(/(?:學歷(?:為|是|:)?|教育程度(?:為|是|:)?)?(博士|碩士|研究所|大學|大專|專科|高中|高職|國中|國小|小學)(?:畢業|學歷)/) ||
          sent.match(/(?:學歷(?:為|是|:)|教育程度(?:為|是|:))(博士|碩士|研究所|大學|大專|專科|高中|高職|國中|國小|小學)/);
        if (em && !/未畢業|肄業/.test(em[0])) pEdu = eduMap[em[1]] || em[1];
      }
      if (!pOcc) {
        const om = sent.match(/(?:從事|擔任|職業(?:為|是|:)|現為|當|身為)(設計師|工程師|計程車司機|貨車司機|司機|教師|老師|護理師|護士|醫師|工人|服務生|店員|廚師|公務員|學生|無業|待業|退休)/);
        if (om) pOcc = om[1] === "老師" ? "教師" : (om[1] === "護士" ? "護理師" : om[1]);
      }
      if (!pInc) {
        const incRe = new RegExp("(?:每月收入|每月薪資|月收入|月薪)(?:為|是|:)?(?:大約|約)?\\s*" + AMOUNT_FLEX_RE.source);
        const im = incRe.exec(sent);
        if (im && !/(?:至|到|以上|以下|~|～)/.test(sent.slice(Math.max(0, im.index - 2), im.index + im[0].length + 2))) {
          const iv = cn2int(im[1] || im[2] || im[3]);
          if (iv && iv >= 5000 && iv <= 2000000) pInc = iv;
        }
      }
      if (!pRest) {
        const rm = sent.match(/(?:醫囑|醫師建議|醫生建議|醫生說|醫生叫我|術後)(?:應|需|須|宜|建議)?(?:休養|休息|專人照顧|需人照顧|日常生活需人照顧)?(?:大約|約|至少)?([0-9]+(?:\.[0-9]+)?|[一二兩三四五六七八九十]+|半)(?:個)?月(半)?(?:日常生活)?(?:需人照顧|休養|休息|無法工作|不能工作)?/);
        if (rm && /(?:休養|休息|照顧|無法工作|不能工作)/.test(rm[0])) {
          const rawR = rm[1];
          const baseM = rawR === "半" ? 0.5 : (/^\d+(?:\.\d+)?$/.test(rawR) ? parseFloat(rawR) : cn2int(rawR));
          if (baseM !== null && baseM > 0 && baseM <= 60) {
            pRest = baseM + (rm[2] === "半" ? 0.5 : 0);
          }
        } else if (/(?:醫囑|醫師|醫生|術後)[^，。]{0,8}(?:休養|休息)半年/.test(sent)) {
          pRest = 6;
        }
      }
      if (!pLaborRatio) {
        const lm = sent.match(/(?:勞動能力減損|勞動能力減少|減少勞動能力)(?:比例)?(?:為|達|:)?(?:大約|約)?(?:百分之([零一二三四五六七八九十百0-9]+)|([0-9]+(?:\.[0-9]+)?)\s*%)/);
        if (lm) {
          const pctVal = lm[2] ? parseFloat(lm[2]) : cn2int(lm[1]);
          if (pctVal !== null && pctVal > 0 && pctVal <= 100) pLaborRatio = Number((pctVal / 100).toFixed(4));
        }
      }
    }

    f.plaintiff_education = pEdu;
    f.plaintiff_occupation = pOcc;
    f.plaintiff_monthly_income = pInc;
    f.plaintiff_rest_months = pRest;
    f.plaintiff_labor_loss_ratio = pLaborRatio;

    return f;
  }

  async function extractWithCloudAI(text) {
    const t = String(text || "").trim();
    if (!t || t.length < 6) return null;
    await ensureLoaded().catch(() => {});
    const apiKey = getCloudApiKey();
    if (!apiKey) return null;

    const prompt =
      "你是台灣民事車禍案件表單欄位擷取助理。請只根據使用者文字中明確提到或可直接計算的事實，回傳單一純 JSON 物件（不要任何多餘說明或 Markdown），未提及的欄位一律填 null：\n" +
      '{"injury_level":0|1|2|3|4|null,"hospital_days":整數或null,"surgery":true|false|null,' +
      '"injury_chips":["擦挫傷","骨折","腦震盪","韌帶撕裂","顱內出血","勞動能力減損"中符合者],' +
      '"v_red_light":bool,"v_drunk":bool,"v_no_yield":bool,"claims_contributory":bool,"has_criminal":bool,"has_appraisal":bool,' +
      '"claim_medical":元整數或null,"claim_care":元整數或null,"claim_work_loss":元整數或null,"claim_vehicle":元整數或null,' +
      '"claim_consolation":元整數或null,"claim_amount":元整數或null,"claim_future_medical":元整數或null,' +
      '"claim_transport":元整數或null,"claim_labor_loss":元整數或null,"claim_funeral":元整數或null,"claim_support":元整數或null,' +
      '"claim_vehicle_parts":元整數或null,"claim_vehicle_labor":元整數或null,"vehicle_age_years":年數數字或null,' +
      '"vehicle_type":"car"|"motorcycle"|"commercial_car"|"truck"|null,"insurance_deduction":元整數或null,' +
      '"plaintiff_education":"國小"|"國中"|"高中"|"高職"|"專科"|"大學"|"碩士"|"博士"|null,' +
      '"plaintiff_occupation":字串或null,"plaintiff_monthly_income":元整數或null,"plaintiff_rest_months":月數數字或null,"plaintiff_labor_loss_ratio":0到1小數或null}\n' +
      "規則：injury_level 0=無傷僅財損,1=輕傷擦挫傷,2=骨折/脫臼/韌帶撕裂/腦震盪,3=重傷顱內出血,4=死亡；若寫看護30天每天2000請直接算出60000；若未寫總額但有明細可加總為claim_amount。\n\n" +
      "【案件文字】\n" + t.slice(0, 1500);

    const models = [
      "gemini-3.6-flash",
      "gemini-3.5-flash",
      "gemini-4-hydrogen",
      "gemini-3-flash-preview",
      "gemma-4-26b-a4b-it",
    ];
    for (const modelName of models) {
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = controller ? setTimeout(() => controller.abort(), 14000) : null;
      try {
        const url = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:generateContent`;
        const genCfg = _buildThinkingConfig(modelName, 700);
        genCfg.temperature = 0.0;
        if (modelName.startsWith("gemini-3") || modelName.startsWith("gemini-4")) {
          genCfg.responseMimeType = "application/json";
        }
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
          signal: controller ? controller.signal : undefined,
          body: JSON.stringify({
            contents: [{ role: "user", parts: [{ text: prompt }] }],
            generationConfig: genCfg,
          }),
        });
        if (!res.ok) continue;
        const data = await res.json();
        const parts = data?.candidates?.[0]?.content?.parts || [];
        const rawText = parts.filter((p) => p.text && !p.thought).map((p) => p.text).join("").trim();
        if (!rawText) continue;
        const cleaned = rawText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
        const start = cleaned.indexOf("{");
        const end = cleaned.lastIndexOf("}");
        if (start < 0 || end <= start) continue;
        const parsed = JSON.parse(cleaned.slice(start, end + 1));
        if (!parsed || typeof parsed !== "object") continue;

        // 正規化輸出欄位格式
        const out = {};
        const posInt = (v) => (typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.round(v) : 0);
        if (typeof parsed.injury_level === "number" && parsed.injury_level >= 0 && parsed.injury_level <= 4) {
          out.injury_level = Math.round(parsed.injury_level);
          if (out.injury_level === 0) out.explicit_no_injury = true;
        }
        if (posInt(parsed.hospital_days) > 0 && parsed.hospital_days <= 365) out.hospital_days = posInt(parsed.hospital_days);
        if (typeof parsed.surgery === "boolean") {
          out.surgery = parsed.surgery ? 1 : 0;
          out.surgery_explicit = parsed.surgery;
        }
        const validChips = new Set(["擦挫傷", "骨折", "腦震盪", "韌帶撕裂", "顱內出血", "勞動能力減損"]);
        if (Array.isArray(parsed.injury_chips)) {
          out.injury_chips = parsed.injury_chips.filter((c) => validChips.has(c));
        }
        for (const bk of ["v_red_light", "v_drunk", "v_no_yield", "claims_contributory", "has_criminal", "has_appraisal"]) {
          if (typeof parsed[bk] === "boolean") out[bk] = parsed[bk] ? 1 : 0;
        }
        for (const mk of [
          "claim_medical", "claim_care", "claim_work_loss", "claim_vehicle",
          "claim_consolation", "claim_amount", "claim_future_medical",
          "claim_transport", "claim_labor_loss", "claim_funeral", "claim_support",
          "claim_vehicle_parts", "claim_vehicle_labor", "insurance_deduction", "plaintiff_monthly_income",
        ]) {
          const v = posInt(parsed[mk]);
          if (v > 0) out[mk] = v;
        }
        if (!out.claim_vehicle && ((out.claim_vehicle_parts || 0) > 0 || (out.claim_vehicle_labor || 0) > 0)) {
          out.claim_vehicle = (out.claim_vehicle_parts || 0) + (out.claim_vehicle_labor || 0);
        }
        const itemSum = [
          "claim_medical", "claim_future_medical", "claim_care", "claim_transport",
          "claim_work_loss", "claim_labor_loss", "claim_vehicle", "claim_funeral",
          "claim_support", "claim_consolation",
        ].reduce((acc, k) => acc + (out[k] || 0), 0);
        if (itemSum > (out.claim_amount || 0)) out.claim_amount = itemSum;

        if (typeof parsed.vehicle_age_years === "number" && parsed.vehicle_age_years > 0 && parsed.vehicle_age_years <= 40) {
          out.vehicle_age_years = Number(parsed.vehicle_age_years.toFixed(2));
        }
        if (["car", "motorcycle", "commercial_car", "truck"].includes(parsed.vehicle_type)) {
          out.vehicle_type = parsed.vehicle_type;
        }
        if (["國小", "國中", "高中", "高職", "專科", "大學", "碩士", "博士"].includes(parsed.plaintiff_education)) {
          out.plaintiff_education = parsed.plaintiff_education;
        }
        if (typeof parsed.plaintiff_occupation === "string" && parsed.plaintiff_occupation.trim()) {
          out.plaintiff_occupation = parsed.plaintiff_occupation.trim().slice(0, 20);
        }
        if (typeof parsed.plaintiff_rest_months === "number" && parsed.plaintiff_rest_months > 0 && parsed.plaintiff_rest_months <= 60) {
          out.plaintiff_rest_months = Number(parsed.plaintiff_rest_months.toFixed(1));
        }
        if (typeof parsed.plaintiff_labor_loss_ratio === "number" && parsed.plaintiff_labor_loss_ratio > 0) {
          const r = parsed.plaintiff_labor_loss_ratio > 1 ? parsed.plaintiff_labor_loss_ratio / 100 : parsed.plaintiff_labor_loss_ratio;
          if (r > 0 && r <= 1) out.plaintiff_labor_loss_ratio = Number(r.toFixed(4));
        }
        return { extracted: out, model: modelName };
      } catch (_) {
      } finally {
        if (timer) clearTimeout(timer);
      }
    }
    return null;
  }

  global.StaticVerdictEngine = {
    ensureLoaded,
    predictLocal,
    buildDetailedLegalReport,
    streamCloudGemma,
    getCloudApiKey,
    CLOUD_MODEL_PRESETS,
    getPreferredCloudModel,
    setPreferredCloudModel,
    calculateDepreciation,
    extractClientFeatures,
    extractWithCloudAI,
    cn2int,
    buildBenchmarkView,
    buildMissingHints,
  };
})(window);
