"""Conservative headline rules for direction of U.S. commercial crude stocks."""

import re

import pandas as pd

# Geography, flows adding to stocks, flows subtracting from stocks, up, down.
# Imports and production add barrels. Exports and refinery runs remove barrels.
# Require a U.S. marker, a crude flow and an explicit change in the same clause.
RULES = {
    "en": (
        r"\b(?:u\.?s(?:\.?a)?\b\.?|(?:united states|permian|us gulf coast)\b)",
        (
            r"\b(?:(?:crude|shale oil|(?:crude )?oil) (?:production|output|imports?)|"
            r"(?:production|output|imports?) of (?:crude|oil))\b"
        ),
        (
            r"\b(?:(?:crude|oil) exports?|exports? of (?:crude|oil)|"
            r"(?:crude|refiner(?:y|ies)) (?:runs?|throughput|inputs?))\b"
        ),
        (
            r"\b(?:ris\w*|ros[ea]|up|increas\w*|grew|grow\w*|climb\w*|jump\w*|"
            r"surge\w*|rebound\w*|record high|hig(?:h|her))\b"
        ),
        (
            r"\b(?:fell|fall\w*|down|drop\w*|cut\w*|declin\w*|decreas\w*|"
            r"slump\w*|slid\w*|plung\w*|sink\w*|sank|low(?:er)?)\b"
        ),
    ),
    "es": (
        r"\b(?:ee\.?\s*uu\.?|estados unidos|estadounidens\w*|permian)\b",
        r"\b(?:producci[oó]n|importaci[oó]n|importaciones)\s+de\s+(?:petr[oó]leo|crudo)\b",
        r"\b(?:exportaci[oó]n|exportaciones|procesamiento)\s+de\s+(?:petr[oó]leo|crudo)\b",
        r"\b(?:sub\w*|aument\w*|crec\w*|alza|repunt\w*)\b",
        r"\b(?:ca[eiíy]\w*|baj\w*|descend\w*|retroced\w*|disminu\w*|reduc\w*)\b",
    ),
    "ru": (
        r"\b(?:сша|соедин[её]нн\w+\s+штат\w+|американск\w+|пермск\w+\s+бассейн\w*)\b",
        r"\b(?:добыч\w*|импорт\w*)\s+(?:сырой\s+|сланцевой\s+)?нефт\w*\b",
        r"\b(?:экспорт\w*|переработ\w*)\s+(?:сырой\s+|сланцевой\s+)?нефт\w*\b",
        r"\b(?:выро[сш]\w*|рост\w*|увелич\w*|р[ао]ст[еёу]\w*|повыс\w*)\b",
        r"\b(?:упа[лвд]\w*|сниж\w*|сниз\w*|сократ\w*|сокращ\w*|паден\w*)\b",
    ),
    "ar": (
        r"(?:الولايات المتحدة|أمريكا|امريكا|(?:ال)?(?:[اأ]مريكي|أميركي)|البرمي)",
        r"(?:[اإ]نتاج|واردات|استيراد)\s+(?:النفط|الخام)",
        r"(?:صادرات|تصدير|تكرير)\s+(?:النفط|الخام)",
        r"(?:ارتفاع|ارتفع|زيادة|يزيد|نمو|صعود)",
        r"(?:انخفاض|انخفض|تراجع|هبوط|تقلص|انكماش)",
    ),
    "fr": (
        r"\b(?:[ée]tats[- ]unis|am[ée]ricain\w*|u\.?s\.?a|permien)\b",
        r"\b(?:production|importations?)\s+(?:de |du |d[’'])?(?:p[ée]trole|brut)\b",
        r"\b(?:exportations?|raffinage)\s+(?:de |du |d[’'])?(?:p[ée]trole|brut)\b",
        r"\b(?:hauss\w*|augment\w*|progress\w*|bond\w*|grimp\w*)\b",
        r"\b(?:baiss\w*|recul\w*|diminu\w*|chut\w*|repli\w*)\b",
    ),
    "de": (
        (
            r"\b(?:u\.?s(?:\.?a)?\b\.?|"
            r"(?:vereinigte\w* staaten|amerikanisch\w*|permian)\b)"
        ),
        r"\b(?:roh[öo]l|erd[öo]l|[öo]l)[- ]?(?:produktion|f[öo]rderung|import\w*)\b",
        r"\b(?:roh[öo]l|erd[öo]l|[öo]l)[- ]?(?:export\w*|verarbeitung)\b",
        r"\b(?:steig\w*|stieg\w*|wachs\w*|w[äa]chs\w*|anstieg\w*|erh[öo]h\w*)\b",
        r"\b(?:sinkt|sank\w*|fall\w*|f[äa]ll\w*|r[üu]ckgang|gesunken|gesenkt)\b",
    ),
}

# Links when the geography comes before/after the flow, then when the change
# comes before/after that domestic flow. Keep the scope inside one headline clause.
LINKS = {
    "en": (
        r"(?:['’]s)?[- ]+",
        r"\s+in\s+(?:the\s+)?",
        r"\s+(?:(?:in|of|the)\s+){0,2}",
        r"\s+(?:(?:has|have|had|is|are|sharply|just|again)\s+){0,2}",
    ),
    "es": (
        r"[- ]+",
        r"\s+(?:(?:en|de los)\s+)?",
        r"\s+(?:(?:de|en|la|del|las)\s+){0,2}",
        r"\s+(?:(?:ha|han|vuelve a)\s+){0,2}",
    ),
    "ru": (
        r"\s+",
        r"\s+(?:в\s+)?",
        r"\s+",
        r"\s+(?:(?:резко|существенно|снова|вновь)\s+)?",
    ),
    "ar": (r"\s+", r"\s+(?:في\s+)?", r"\s+(?:في\s+)?", r"\s+"),
    "fr": (
        r"[- ]+",
        r"\s+(?:(?:aux|en)\s+)?",
        r"\s+(?:(?:de|du|des|la)\s+){0,2}",
        r"\s+(?:(?:a|ont|est en|sont en)\s+)?",
    ),
    "de": (r"[- ]+", r"\s+in\s+(?:den\s+)?", r"\s+(?:(?:der|die|bei)\s+)?", r"\s+"),
}

CLAUSE_BREAK = re.compile(r"[;:!?|–—،]|\s[/–-]\s")
PREDICTION = re.compile(
    r"\b(?:forecasts?|expected|expects?|predict\w*|could|projected|outlook|"
    r"if|might|would|will|seeks?|plans?|not|no|не|если|может|будет|"
    r"prev[ée]\w*|pronostic\w*|prognose\w*|erwart\w*|devrait|solicita\w*|"
    r"прогноз\w*|ожида\w*)\b|(?:توقع|متوقع|مطالب|تطالب)",
    re.IGNORECASE,
)


def compile_rules() -> dict[str, list[tuple[int, re.Pattern]]]:
    compiled = {}
    for language, (geography, inflow, outflow, up, down) in RULES.items():
        before_flow, after_flow, before_change, after_change = LINKS[language]
        compiled[language] = []
        for flow, direction, sign in (
            (inflow, up, 1),
            (outflow, down, 1),
            (inflow, down, -1),
            (outflow, up, -1),
        ):
            domestic_flow = (
                rf"(?:{geography}{before_flow}{flow}|{flow}{after_flow}{geography})"
            )
            pattern = (
                rf"{direction}{before_change}{domestic_flow}|"
                rf"{domestic_flow}{after_change}{direction}"
            )
            compiled[language].append((sign, re.compile(pattern, re.IGNORECASE)))
    return compiled


def score_headline(title: str, rules: list[tuple[int, re.Pattern]]) -> int:
    if title.rstrip().endswith(("?", "؟")) or PREDICTION.search(title):
        return 0
    scores = {
        sign
        for clause in CLAUSE_BREAK.split(title)
        for sign, pattern in rules
        if pattern.search(clause)
    }
    return scores.pop() if len(scores) == 1 else 0


def score_headlines(articles: pd.DataFrame) -> pd.Series:
    """Use NA for unsupported languages and zero when a supported rule abstains."""
    result = pd.Series(pd.NA, index=articles.index, dtype="Int8", name="direction")
    for language, rules in compile_rules().items():
        headlines = articles.loc[articles.language.eq(language), "title"]
        result.loc[headlines.index] = headlines.map(
            lambda title, rules=rules: score_headline(title, rules)
        )
    return result
