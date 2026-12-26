"""Twenty-five independently authored temporal probes on full TRIVIA+ test articles.

The first exchange changes the temporal conclusion. The second exchange is
neutral for both versions. Strings in exchange specs identify unique anchors,
with an optional second string identifying a smaller span within that anchor.
"""
from collections import Counter
import json
import re


def _span(text, spec):
    anchor, token = (spec, spec) if isinstance(spec, str) else spec
    if text.count(anchor) != 1 or anchor.count(token) != 1:
        raise ValueError(f"Unresolved temporal probe anchor: {spec}")
    start = text.index(anchor) + anchor.index(token)
    return start, start + len(token)


def _swap(text, pair):
    (a, b), (c, d) = sorted(_span(text, spec) for spec in pair)
    if b > c or text[a:b] == text[c:d]:
        raise ValueError("Invalid temporal probe exchange")
    return text[:a] + text[c:d] + text[b:c] + text[a:b] + text[d:]


# Article ID, target swap, neutral swap, question, paraphrase, two answers,
# and the rule used in checking the contrast. No model outputs are consulted.
_CASES = [
    (2602, ("1962", "1982"), ("Marilyn Monroe", "Tony Curtis"),
     "Which of Missing and The Days of Wine and Roses came out first?",
     "Which was the earlier Jack Lemmon drama, The Days of Wine and Roses or Missing?",
     ("The Days of Wine and Roses", "Missing"),
     "Take the 1962 film rather than the 1982 film. The order of two co-stars is irrelevant."),

    (2607, (("March 4, 2013", "March"), ("January 4, 2016", "January")),
     (("graphics and presentation", "graphics"), "presentation"),
     "In what month did the first graphics change described after 2012 occur?",
     "Which month saw the 2013 graphics refresh that left the music unchanged?",
     ("March", "January"),
     "The first refresh after 2012 is dated the fourth day of a month in 2013, not 2016."),

    (2629, ("1902", "1903"), ("stationary", "marine"),
     "Which came first, Richard's patent application or the construction of the third Buick?",
     "Was the third Buick built first, or did Richard apply for the patent first?",
     ("Richard's patent application", "The construction of the third Buick"),
     "Compare the application date to the third car's construction date. The grant was later in 1904."),

    (2701, ("1625", "1613"), ("Wieliż", "Puńsk"),
     "Which post came later for Gosiewski, Speaker of the Parliament or Palatine-Governor of Smolensk?",
     "Of his Smolensk governorship and parliamentary speakership, which is listed against the later year?",
     ("Palatine-Governor of Smolensk", "Speaker of the Parliament"),
     "Choose the office dated 1625 over the one dated 1613. District names do not affect either date."),

    (2727, ("1914", "1915"), ("Maagen", "Ternen"),
     "Which began earlier, OV flying boat production or the establishment of the two naval flying stations?",
     "Which started first, the rollout of naval flying stations or the production run of OV flying boats?",
     ("OV flying boat production", "The establishment of the naval flying stations"),
     "Compare the beginning of the production period with the first of the station years."),

    (2730, (("Guatemala in 2006", "2006"), ("12.9% in 2009", "2009")),
     (("gross domestic product and development", "gross domestic product"),
      ("gross domestic product and development", "development")),
     "Whose reported poverty rate refers to the later year, Guatemala's or that of Latin America as a whole?",
     "Which area has the more recent poverty figures in this passage, Latin America as a whole or Guatemala?",
     ("Latin America as a whole", "Guatemala"),
     "Of the two poverty reports, choose the one from 2009. GDP and fertility observations are unrelated."),

    (2756, ("2005", "2006"), ("Generator Rex), an episode of Generator Rex", "Black Mirror), an episode of Black Mirror"),
     "Which Beyond the Sea album came out later, the Dark Moor album or the K album?",
     "Which was released more recently, K's or Dark Moor's album of that name?",
     ("The K album", "The Dark Moor album"),
     "The later of these two albums has the year 2006. The TV listings are independent."),

    (2820, (("On 11 June", "11"), ("On 15 June", "15")),
     (("Kosovo Vilayet and Scutari Vilayet", "Kosovo Vilayet"),
      ("Kosovo Vilayet and Scutari Vilayet", "Scutari Vilayet")),
     "Where did Mehmed V go earlier in June, Skopje or the site of the Battle of Kosovo?",
     "Which of the two visits by the sultan fell on the earlier June date?",
     ("Skopje", "The site of the Battle of Kosovo"),
     "Choose the visit dated June 11 rather than June 15, irrespective of narration order."),

    (2828, ("May", "April"), ("AH-1 Cobra", "OH-6 Cayuse"),
     "In which month was Troop H/10th Air Cavalry formed?",
     "What month of 1972 is given for the creation of Troop H of the 10th Air Cavalry?",
     ("April", "May"),
     "The formation happened in 1972. The award was in 1969. The list of helicopters is incidental."),

    (2830, ("1517", "1515"), (("grievances and demands for damages", "grievances"), "demands for damages"),
     "Which happened later, the removal of Fadrique de Acuña or the Parliament meeting without Charles V?",
     "Of the meeting in Charles V's absence and the viceroy's deposition, which came last?",
     ("The meeting without Charles V", "The removal of Fadrique de Acuña"),
     "Compare the dates of the two events, excluding the separate reference to the oath in 1516."),

    (2836, ("April", "February"),
     ("the reformed system of taxation", "the standing army"),
     "In which month was Ferdinand crowned in Pressburg?",
     "What month is given for the 1527 coronation in Pressburg?",
     ("February", "April"),
     "The coronation on the 24th and the death of Corvinus on the 6th take place in different months."),

    (2848, ("2013", "2009"),
     ("Republican Chris Christie with 1,057 votes (12.0% vs. 41.7%)",
      "Independent Chris Daggett with 355 votes (4.0% vs. 5.9%)"),
     "Which Democrat led the city's vote in the earlier of the two gubernatorial elections?",
     "Who received the most votes in the city in the first of these elections by date?",
     ("Jon Corzine", "Barbara Buono"),
     "Use the Democratic candidate in the 2009 result. The order of the losing candidates has no effect."),

    (2857, ("2003", "2008"), ("medical personnel", "registered nurses"),
     "Which WHO estimate is earlier, the one on obesity or the one on smoking?",
     "Was the older of the two WHO figures for Bolivia about smoking or obesity?",
     ("Smoking", "Obesity"),
     "The earlier WHO estimate is dated 2003. The World Factbook contains other statistics."),

    (2644, (("March 15, 1964", "15"), ("Oct. 10, 1975", "10")),
     ("actress", ("actress and singer", "singer")),
     "When in March did Elizabeth Taylor first marry Richard Burton?",
     "On what date in 1964 did Taylor and Burton get married?",
     ("March 15", "March 10"),
     "Swap only the days of the two Burton weddings. Both March dates come after the Fisher divorce."),

    (2862, ("2017–18", "2014–15"),
     (("two and three wheelers", "two"), ("two and three wheelers", "three")),
     "Which figure refers to the later fiscal period, the service export value or the technology start-up count?",
     "Between the number of technology start-ups and the value of service exports, which statistic is more recent?",
     ("The service export value", "The technology start-up count"),
     "Select the statistic reported for 2017–18. The vehicle production figures do not enter the comparison."),

    (2868, ("2004", ("from 1990 to 2003", "2003")), ("Argentina", "Brazil"),
     "In which year did services account for nearly half of Paraguay's GDP?",
     "What year does the passage attach to the roughly 50 percent share of GDP in services?",
     ("2004", "2003"),
     "Use the year attached to the GDP share rather than the endpoint of the growth rate interval."),

    (2870, (("through 2002", "2002"), ("In 2003", "2003")), ("Brazil", "Argentina"),
     "Which happened first, the end of the reported decline in tourism receipts or the 38 percent hotel occupancy figure?",
     "Which is dated earlier, Paraguay's 38 percent hotel occupancy observation or the last year of the annual fall in receipts?",
     ("The end of the reported decline in receipts", "The 38 percent hotel occupancy figure"),
     "Compare the final year of falling receipts with the observation of 38 percent occupancy, not the increase in 2004."),

    (2588, (("26 November 1949", "November"), ("March 1950", "March")),
     (("name and symbol", "name"), ("name and symbol", "symbol")),
     "In which month was India's first Chief Election Commissioner appointed?",
     "In what month of 1950 was Sukumar Sen appointed to the first Chief Election Commissioner post?",
     ("March", "November"),
     "The appointment is dated 1950. The constitutional adoption is dated 1949. Both precede the election."),

    (2985, (("07/24/2009", "24"), ("11/03/2009", "03")), ("West Riverview Expressway", "West Grand Avenue"),
     "On what date was the Rapids Mall entry created?",
     "What is the July creation date of this record, as distinct from the November update?",
     ("July 24, 2009", "July 3, 2009"),
     "The two month/day/year dates exchange days, and the creation still precedes the update."),

    (3056, ("2008", "2005"), ("Freddie King", "Stevie Ray Vaughan"),
     "Which happened first, Bo Bice performing Heaven on American Idol or the song appearing in Guitar Hero: On Tour?",
     "Which use of Heaven came earlier, the Nintendo DS game or the American Idol performance by Bo Bice?",
     ("Bo Bice's performance", "The Nintendo DS game"),
     "Compare the two post-release dates, 2005 and 2008. The reviewer's list of influences is independent."),

    (3124, ("1803", "1918"), ("Alamanni", "Thuringians"),
     "Which group claimed the title of Duke of Franconia until a later date?",
     "Who retained a claim to the ducal title more recently, the Würzburg bishops or the kings of Bavaria?",
     ("The kings of Bavaria", "The Würzburg bishops"),
     "The later endpoint is 1918. The passage gives no start dates for these claims."),

    (3160, ("Galagas", "Xevious"), (("7800 and Master System", "7800"), ("7800 and Master System", "Master System")),
     "Which Atari game in the release gap example appeared first?",
     "Of the two titles used to illustrate the 1986 gap in Atari releases, which came out earlier?",
     ("Galagas", "Xevious"),
     "The title in the August slot precedes the one in November. The article spells the first title Galagas."),

    (3163, ("1987s", "1992s"), ("Denmark", "France"),
     "Which of Whitney Houston's two previous New Zealand chart-toppers was more recent?",
     "Before My Love Is Your Love, which of the other New Zealand number ones mentioned came later?",
     ("I Will Always Love You", "I Wanna Dance with Somebody"),
     "Choose the song tied to 1992 rather than 1987. The countries in another chart list are incidental."),

    (3169, ("1902", "1905"), (("state and federal lands", "state"), ("state and federal lands", "federal")),
     "Which occurred first, the 10th Cavalry's return from the Philippines or the 9th Cavalry's park ranger assignment?",
     "Which event came earlier by year, the 9th becoming park rangers or the 10th returning from the Philippines?",
     ("The 10th Cavalry's return", "The 9th Cavalry's park ranger assignment"),
     "Compare the two stated years, ignoring the separate 1915–1942 war plans."),

    (3212, ("1982", "1991"), ("St. Pauli Girl Lager, a pale lager", "St. Pauli Girl Special Dark"),
     "Which came first, the US launch of St. Pauli Non-Alcoholic or the start of the annual model selection?",
     "Which event is earlier in the brand's account, choosing a model every year or the first US non-alcoholic sales?",
     ("Annual model selection", "The first US sale of St. Pauli Non-Alcoholic"),
     "Compare the 1982 and 1991 references. The 1975 distribution date concerns the broader brand."),
]


def build(root):
    path = root / ".scratch/transfer_data/trivia.jsonl"
    with path.open(encoding="utf-8") as file:
        articles = {r["id"]: r["context"] for r in map(json.loads, file)}
    output = []
    for i, (num, target, neutral, question, paraphrase, answers, note) in enumerate(_CASES, 1):
        key = f"trivia:{num}"
        original = articles[key]
        changed = _swap(original, target)
        control = _swap(original, neutral)
        contexts = [original, changed, control, _swap(changed, neutral)]
        if len(set(contexts)) != 4 or contexts[-1] != _swap(control, target):
            raise ValueError(f"Non-independent timeline exchanges: {key}")
        bag = Counter(re.findall(r"\w+|[^\w\s]", original))
        if any(len(x) != len(original) or Counter(re.findall(r"\w+|[^\w\s]", x)) != bag for x in contexts[1:]):
            raise ValueError(f"Word content changed: {key}")
        output.append(dict(id=f"timeline-{i:02d}", family="timeline", source=key, prompt=question,
                           paraphrase=paraphrase, answers=list(answers), contexts=contexts, note=note))
    if len(output) != 25 or len({r["contexts"][0] for r in output}) != 25:
        raise ValueError("Expected 25 independent timeline probes")
    return output
