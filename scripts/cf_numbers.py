"""Numerical counterfactuals on 25 distinct original English TRIVIA+ test articles.

Each anchor begins with the number to move. The suffix uniquely identifies a
mention even when the passage contains that number in multiple propositions.
Only the two numbers move. Neutral exchanges leave the requested relation intact.
"""
from collections import Counter
import json
from pathlib import Path
import re


# source ID, meaningful exchange, control exchange, two questions, two answers,
# and the reason why the meaningful exchange changes the supported answer.
CASES = (
    (2951, ("15-yard TD pass", "13-yard TD pass"), ("4-yard TD run", "3-yard TD run"),
     "Of Josh McCown's touchdown passes with stated distances, who caught the longer one?",
     "Among the reported yardages for McCown touchdown passes, which receiver had the larger gain?",
     ("Tim Dwight", "Jerry Porter"),
     "Dwight and Porter caught the 15- and 13-yard passes. Henry's two rushing distances are irrelevant."),
    (3180, ("55-yard TD pass", "12-yard TD pass"), ("27-yard field goal", "25-yard field goal"),
     "Who caught Philip Rivers' longest touchdown pass in this game?",
     "Which receiver was on the end of the longest scoring throw by Rivers?",
     ("Seyi Ajirotutu", "Randy McMichael"),
     "The 55-yard score changes receivers. The remaining 28- and 11-yard scores are shorter."),
    (3153, ("23-yard field goal", "21-yard field goal"),
     ("6-yard touchdown pass", "12-yard touchdown pass"),
     "In which quarter did Shaun Suisham kick his shorter field goal?",
     "When did Suisham make the field goal from the shorter distance? Give the quarter.",
     ("fourth quarter", "third quarter"),
     "Suisham kicked in the third and fourth quarters. The 21-yard attempt is the shorter one."),
    (3173, ("59 yards", "73 yards"), ("18 for 59 yards", "23 for 73 yards"),
     "Which Eagles quarterback finished with more passing yards?",
     "Who had the higher passing yardage for Philadelphia?",
     ("Kevin Kolb", "Donovan McNabb"),
     "The two quarterbacks passed for 59 and 73 yards. Swapping attempts does not change yards."),
    (3187, ("32-yard TD pass", "19-yard TD pass"), ("1-yard TD run", "6-yard TD run"),
     "Who caught the longest touchdown pass in the first half?",
     "Which player made the longest touchdown reception before halftime?",
     ("David Patten", "Marques Colston"),
     "The 32-yard reception moves between Patten and Colston. The other first-half catches were shorter."),
    (2891, ("36-yard field goal", "39-yard field goal"), ("35-yard TD", "38 yards out"),
     "Who made the shorter field goal in the opening quarter?",
     "In the first quarter, which kicker scored from closer range?",
     ("Shaun Suisham", "Billy Cundiff"),
     "The first quarter includes two kicks of 36 and 39 yards. The third kick came later."),
    (2881, ("37-yard touchdown pass", "25-yard touchdown pass"),
     ("27-yard field goal", "34-yard field goal"),
     "Which Jets receiver caught the longer touchdown pass, including overtime?",
     "Who made the longest touchdown reception for New York across regulation and overtime?",
     ("Santonio Holmes", "Jerricho Cotchery"),
     "Compare the 37-yard overtime score with the 25-yard second-quarter score. Field goals do not count."),
    (3174, ("4-yard touchdown pass to wide receiver", "3-yard touchdown pass"),
     ("35-yard field goal", "24-yard field goal"),
     "Which went farther, Steve Smith's first touchdown catch or Justin Peelle's touchdown catch? Name the player.",
     "Between Justin Peelle's scoring reception and Steve Smith's first one, who scored from farther out?",
     ("Steve Smith", "Justin Peelle"),
     "Only Smith's first catch is compared with Peelle's. Smith's second catch is outside the question."),
    (3177, ("20-yard field goal", "45-yard field goal"), ("19-yard TD pass", "43-yard TD pass"),
     "Who kicked the shortest field goal in the game?",
     "Which kicker made the game's field goal from the closest range?",
     ("Mike Nugent", "Matt Bryant"),
     "The shortest kick is 20 yards in either account. The 33-yard kick does not affect the minimum."),
    (3179, ("12-yard TD pass", "4-yard TD pass"), ("37-yard field goal", "30-yard field goal"),
     "Who caught Matt Schaub's shorter touchdown pass?",
     "Which receiver scored from closer range on a throw from Schaub?",
     ("Kevin Walter", "Andre Johnson"),
     "The 4-yard reception is shorter than the 12-yard reception. The kicks belong to other players."),
    (2946, ("39-yard field goal", "34-yard field goal"),
     ("14-yard touchdown pass", "22-yard touchdown pass"),
     "Which kicker made the longest field goal before halftime?",
     "Who scored the first half's longest field goal?",
     ("Ryan Succop", "Matt Bryant"),
     "The longest first-half field goal is 39 yards. Bryant's later 41-yard kick is excluded."),
    (2880, ("19-yard touchdown pass", "15-yard touchdown pass"),
     ("5-yard TD pass", "12-yard touchdown pass"),
     "Which quarterback threw the longest touchdown pass with a stated distance?",
     "In the Colts–Broncos game, which passer had the longest scoring throw among those with reported yardages?",
     ("Peyton Manning", "Jake Plummer"),
     "The scoring pass of 19 yards exceeds the other three of 15, 12 and 5 yards."),
    (2942, ("10 yards for a touchdown", "86 yards for a touchdown"),
     ("32-yard field goal", "38-yard field goal"),
     "Who scored on the longer defensive return, Craig Terrill or Patrick Willis?",
     "Between the interception return and the fumble return for touchdowns, who ran farther?",
     ("Patrick Willis", "Craig Terrill"),
     "Willis returned an interception and Terrill a fumble. The longer return covered 86 yards."),
    (3185, ("24-yard TD pass", "14-yard TD pass"), ("43-yard field goal", "40-yard field goal"),
     "Which quarterback threw the longer touchdown pass in the second quarter?",
     "Whose second-quarter scoring throw covered more yards?",
     ("Derek Anderson", "Cleo Lemon"),
     "Anderson and Lemon completed scoring passes of 24 and 14 yards in that quarter."),
    (2879, ("59-yard rushing TD", "62-yard catch"), ("38-yard field goal", "25-yard field goal"),
     "Who scored Baltimore's longest touchdown in the first half?",
     "Before halftime, which Ravens player scored a touchdown from the greatest distance?",
     ("Derrick Mason", "Ray Rice"),
     "The first-half touchdowns were a catch and run and a rushing score. The longer play covered 62 yards."),
    (3170, ("26-yard TD pass", "48-yard TD pass"), ("26-yard field goal", "43-yard field goal"),
     "Who caught the shorter of Jay Cutler's touchdown passes?",
     "Which Denver receiver scored from fewer yards out on a passing play?",
     ("Eddie Royal", "Darrell Jackson"),
     "Cutler's two scoring passes went to Royal and Jackson. The shorter one covered 26 yards."),
    (2922, ("16.6% English", "13.8% Irish"), ("11.9% United States", "7.0% Italian"),
     "Which ancestry was more common in the county, Irish or English?",
     "Did more county residents report English or Irish ancestry?",
     ("English", "Irish"),
     "Ancestry shares are 16.6% and 13.8%. First-language data answer a different question."),
    (2762, ("4.52% Asian", "1.03% African American"), ("0.29% Native American", "0.04% Pacific"),
     "Which group represented a smaller share of the village, Asian or African American residents?",
     "Were African American or Asian residents the less numerous group in the census?",
     ("African American", "Asian"),
     "Compare 1.03% with 4.52% of the same population. The other two exchanged shares are smaller than both."),
    (2925, ("3,948", "3,265"), ("13,444", "11,330"),
     "Which language had more speakers in the state, Korean or Arabic?",
     "Was Arabic or Korean spoken by more people according to the counts?",
     ("Korean", "Arabic"),
     "Both rounded rates are 0.1%, but 3,948 speakers exceed 3,265. German and Vietnamese are irrelevant."),
    (2853, ("28.3%", "32.7%"), ("97.3 males", "94.5 males"),
     "Which age group accounted for the largest share of the city's population?",
     "What was the most populous age bracket in the city?",
     ("25 to 44", "under the age of 18"),
     "The 32.7% group ranks first and the 28.3% group second. Sex ratios do not affect that ranking."),
    (2938, ("1,619,000", "1,446,000"), ("40,000 retired", "50,000 spouses"),
     "Which listed year had the second largest active UAW membership?",
     "In what year was the UAW's active membership second highest among the figures given?",
     ("1980", "1970"),
     "The second-highest count is 1,446,000. Figures about pensions relate to a different union."),
    (3134, ("0.72% speak Punjabi", "0.54% speak Cantonese"), ("1.20% speak Hmong", "1.12% speak Laotian"),
     "In Richmond, which language had a smaller share of speakers, Punjabi or Cantonese?",
     "Was Cantonese or Punjabi spoken by a lower percentage of Richmond residents?",
     ("Cantonese", "Punjabi"),
     "The smaller percentage of Richmond residents is 0.54%, compared with 0.72%."),
    (2921, ("0.4% British Bangladeshi", "0.6% British Chinese"),
     ("1.1% Irish migration", "0.2% Gypsy"),
     "Which group was larger in the census, British Chinese or British Bangladeshi?",
     "Did the census report a higher share for British Bangladeshi or British Chinese people?",
     ("British Chinese", "British Bangladeshi"),
     "The 0.6% group exceeds the 0.4% group. The neutral edit is in a separate census category."),
    (2915, ("5.1 million", "4.7 million"), ("4.1 million", "3.2 million"),
     "Which country had more residents born outside the EU in 2010, France or the United Kingdom?",
     "In 2010, did the United Kingdom or France have the larger population born outside the EU?",
     ("France", "United Kingdom"),
     "The reported counts in these countries are 5.1 and 4.7 million. Counts for Spain and Italy are irrelevant."),
    (2859, ("50.5% of the vote", "51.3% to"), ("47.2% for", "46.3% in"),
     "Comparing 2004 and 2008, which winner received a higher vote percentage in Clallam County?",
     "Who secured the larger winning vote share in Clallam County across the 2008 and 2004 presidential races?",
     ("George W. Bush", "Barack Obama"),
     "Compare the winners' shares of 51.3% and 50.5%. Both still win when the losing shares are exchanged."),
)


def _locate(text, anchor):
    matches = list(re.finditer(r"(?<![\d.,])" + re.escape(anchor) + r"(?!\d)", text))
    if len(matches) != 1:
        raise ValueError(f"Expected one occurrence of {anchor!r}, got {len(matches)}")
    token = re.match(r"[0-9]+(?:[.,][0-9]+)*", anchor)[0]
    return matches[0].start(), token


def _exchange(text, *pairs):
    # Resolve every anchor on the original. Edits can change the anchor's suffix.
    swaps = []
    for a, b in pairs:
        i, x = _locate(text, a)
        j, y = _locate(text, b)
        swaps.extend(((i, x, y), (j, y, x)))
    for i, old, new in sorted(swaps, reverse=True):
        if text[i:i+len(old)] != old or old == new:
            raise ValueError("Overlapping anchors or ineffective exchange")
        text = text[:i] + new + text[i+len(old):]
    return text


def build(root):
    path = Path(root) / ".scratch/transfer_data/trivia.jsonl"
    with path.open(encoding="utf-8") as file:
        articles = {r["id"]:r["context"] for r in map(json.loads, file)}
    excluded = {articles[k] for k in ("trivia:3144", "trivia:2910")}
    records = []
    for i, (number, change, neutral, prompt, paraphrase, answers, note) in enumerate(CASES, 1):
        source = f"trivia:{number}"
        article = articles[source]
        if article in excluded:
            raise ValueError(f"Blocked or repeated source: {source}")
        excluded.add(article)
        contexts = [article, _exchange(article, change), _exchange(article, neutral),
                    _exchange(article, change, neutral)]
        words = lambda text: Counter(re.findall(r"\w+|[^\w\s]", text))
        if (len(set(contexts)) != 4 or any(len(c) != len(article) or words(c) != words(article)
                                           for c in contexts)):
            raise ValueError(f"Lexical invariants failed: {source}")
        records.append(dict(id=f"numbers-{i:02}", family="numbers", source=source,
                            prompt=prompt, paraphrase=paraphrase, answers=list(answers),
                            contexts=contexts, note=note))
    return records
