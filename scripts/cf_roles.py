"""Hand-authored English role reversals with independent neutral swaps.

Only bracketed occurrences move. Repeated unbracketed mentions are deliberate
distractors and stay fixed. No source material or predictions are needed.
"""

from collections import Counter
import re


# (correct and alternative answers, neutral pair, question, rewording, rationale,
#  source passage). The first answer is correct in the unmodified passage.
_CASES = (
    (
        ("Alder Marine", "Seabrook Works"), ("steel", "timber"),
        "Which company bought the floating crane?",
        "Who became the new owner of the crane at the close of the sale?",
        "The purchaser acquires the crane from the other shipyard.",
        """Alder Marine hosted a press briefing in its canteen on Friday. While staff
        moved {X} into the west shed and {Y} into the east shed, the two
        shipyards announced a deal after six weeks of talks. Under the
        final agreement, {A} purchased the floating crane from {B}. The
        sale closed at noon. The crane will remain tied up at its old
        berth until the harbor master approves a tow.""",
    ),
    (
        ("Imani Reed", "Dana Bell"), ("Nora", "Felix"),
        "Who actually served as the judge for the final debate?",
        "Who took over when the scheduled judge withdrew before the final?",
        "The person named on the printed program withdrew. The replacement judged the final.",
        """A last-minute change to the debate schedule caught several reporters
        by surprise. The printed program listed {B} as the sole judge for the
        final. An hour before the round, that judge withdrew. The organizers
        called in {A} as the replacement, and the final went ahead with a
        single judge. At the awards dinner, {X} presented the team medals
        while {Y} handed out certificates to the student volunteers.""",
    ),
    (
        ("Cedar Wharf", "Mill Quay"), ("copper", "zinc"),
        "Which terminal could unload freight without paying the temporary levy?",
        "Where did the port waive the extra unloading fee?",
        "Only the terminal named in the exception qualifies for the waiver.",
        """The port authority has published the rules for the two inland freight
        terminals. Both terminals will accept {X} on Monday and {Y} on
        Wednesday. Every shipment unloaded at either terminal incurs a
        temporary levy, with one exception. Freight unloaded at {A} is
        exempt. The manager at {B} has already issued invoices for the
        first week. The levy is due to expire when repairs to the eastern
        lock are complete.""",
    ),
    (
        ("Linden Gallery", "Marsh Museum"), ("June", "August"),
        "Which institution lent the portrait for the exhibition?",
        "Who owned the portrait while the other institution displayed it?",
        "A borrower must return the portrait to the lender, who retains title.",
        """The new exhibition at {B} includes the only surviving portrait of
        the city's first photographer. Under a loan signed last winter, the
        painting must be returned to its owner, {A}, when the show closes in
        October. The catalogue also lists two public talks, one on the history
        of glass negatives in {X} and another on studio lighting in {Y}.
        Marsh Museum supplied the photographs for the catalogue cover.""",
    ),
    (
        ("Ravi Patel", "Ellis King"), ("beech", "ash"),
        "Who trained the apprentice in steam bending?",
        "Which craftsperson was the instructor in the boatyard's steam bending course?",
        "The apprentice learned the technique from the instructor.",
        """Ellis King wrote a short piece about the spring course for the yard
        newsletter. At the boatyard each apprentice spends a month with a
        single instructor before joining the repair crew. The shop used
        {X} for the first trial and {Y} for the second. During this course
        {B} learned steam bending from {A}. The apprentice made three ribs
        for a small fishing boat and recorded the results in a notebook.""",
    ),
    (
        ("Birch", "Juniper"), ("dawn", "midnight"),
        "Which server supplied the records during the recovery?",
        "What was the source server for the data copy?",
        "The machine at the receiving end was overwritten with a copy from its peer.",
        """The overnight recovery report describes a one-way copy between two
        servers. A technician used a complete snapshot of {A} to replace
        the records on {B}. The copy finished before the office reopened.
        No changes were written back to the source during the operation.
        Routine checks on the two machines will resume next week, with
        storage checks at {X} and clock checks at {Y}. The report is filed
        under the joint service contract for Birch and Juniper.""",
    ),
    (
        ("Mara Cole", "Robin Dunn"), ("green", "white"),
        "Who ran the last leg of the relay?",
        "Which runner took the baton at the final exchange?",
        "The runner who receives the baton at the last exchange completes the race.",
        """Marshals placed {X} flags at the entrance to the relay exchange zone and
        {Y} flags at the exit. A photograph taken at the last exchange
        settled a dispute about the running order. It shows {A} taking the
        baton from {B} just inside the zone. The team finished in second
        place, less than a second behind the winners. A separate
        photograph of Mara Cole appeared on the front of the meet program.""",
    ),
    (
        ("Kingfisher Hall", "Hawthorn Hall"), ("north", "south"),
        "Which hall was left out of the renewal?",
        "For which building did the council decide against extending the lease?",
        "The renewal covered the approved building alone.",
        """Minutes of the April council meeting record a small grant to repair the
        {X} entrance to the library and a larger grant for the {Y}
        entrance to the pool. Both repairs are scheduled for the school
        holidays. The council also considered extending the leases on two
        community halls. Members voted to renew the lease on {B} alone.
        The motion to include {A} was defeated by three votes.""",
    ),
    (
        ("Quiet Water", "Stone Orchard"), ("Leona Gray", "Tomas Field"),
        "What was the title of the radio play that inspired the film?",
        "Which work was adapted for the screen?",
        "The work used as the basis for the film is the radio play.",
        """The closing credits describe the film {B} as an adaptation of
        {A}, a radio play first broadcast by a local station. The screenwriter
        kept the original dialogue but moved the action to the coast. At the
        festival screening, producer {X} discussed the casting process and
        cinematographer {Y} explained the night scenes. The festival shop sold
        a set of postcards carrying the title Quiet Water.""",
    ),
    (
        ("Maple Transit", "Orbit Freight"), ("York", "Bath"),
        "Which company was represented by Lena Park at the signing?",
        "On whose behalf did Lena Park sign the contract?",
        "The signature block identifies the principal represented by Lena Park.",
        """The contract establishes a shared ticket office for the summer shuttle.
        The parties agreed to keep the original contract in {X} and a
        certified copy in {Y}. Lena Park signed on behalf of {A}. Across
        the table, Theo Lin signed for {B}. Neither signatory will manage
        the office. A joint statement confirmed that passengers may
        continue buying tickets through either company's existing
        telephone service.""",
    ),
    (
        ("Westmere Foods", "Hilltop Farms"), ("April", "March"),
        "Which party was ordered to cover the other side's inspection costs?",
        "Who had to pay the reimbursement ordered by the arbitrator?",
        "The party ordered to reimburse the other bears the expense.",
        """Hilltop Farms requested a copy of the final decision. The case file
        includes photographs of the loading bay taken in {X} and a map of
        the access road drawn in {Y}. The arbitrator rejected both claims
        for lost profits arising from the delayed delivery. The sole
        monetary award was an order that {A} reimburse {B} for the cost of
        the independent inspection. No penalty was imposed for the delay
        itself.""",
    ),
    (
        ("Summit Unit", "Valley Unit"), ("lanterns", "blankets"),
        "Which rescue team received the spare radio?",
        "Who had the spare radio after the equipment handover?",
        "The team at the destination of the handover received the radio.",
        """At the trail junction, the leader of the {B} handed the only
        spare radio to the leader of the {A}. The teams then continued along
        separate routes and reported their positions every half hour. The
        equipment log also notes that volunteers put the {X} in the first
        supply truck and the {Y} in the second. The last entry records
        a call from the Valley Unit just before sunset.""",
    ),
    (
        ("Rook Island", "Plover Island"), ("sand", "gravel"),
        "On which island did the relocated tortoises end up?",
        "What was the destination of the tortoise relocation?",
        "The tortoises moved to the receiving island in a single trip.",
        """The field station on Rook Island processed all of the camera footage for
        the annual report. Rangers on {A} welcomed eighteen tortoises
        relocated from {B} in a single trip. Rangers marked each shell
        with a small dot to distinguish the newcomers from resident
        animals. The project also funded two nesting plots. The plot
        beside the field station was covered with {X} and the plot near
        the old pier with {Y}.""",
    ),
    (
        ("Finn Morgan", "Alex Ellis"), ("Sofia", "Milan"),
        "Who received the travel grant?",
        "Which person benefited from the grant awarded by the society?",
        "The nominee receives the grant and the nominator receives a letter of thanks.",
        """The society awards one travel grant each year on the recommendation
        of a member. This year's successful nomination came from {B}, who
        proposed {A} for the award. The committee sent the grant to the
        nominee and a letter of thanks to the nominator. In other news, the
        society will hold its spring workshop in {X} and its autumn symposium
        in {Y}. Applications for next year's grant open in November.""",
    ),
    (
        ("Beacon Optics", "Granite Labs"), ("prisms", "mirrors"),
        "Who obtained permission to manufacture the new lens?",
        "Which company was the licensee under the lens agreement?",
        "The licensee is the company granted permission by the patent holder.",
        """Beacon Optics sponsored the fair's student design award. At the same
        event, the organizers displayed {X} in the main case and {Y} in
        the side case. A licensing deal for a new lens design took effect
        on Monday. {A} was granted manufacturing rights by {B}, which
        retains the patent. The license covers production for five years
        and contains no option to buy the patent.""",
    ),
    (
        ("Jamie Moss", "Drew Hart"), ("east", "west"),
        "Who made the pass that led directly to the winning goal?",
        "Which player was credited with the assist on the winner?",
        "The sole assist was awarded to the provider of the final pass.",
        """Supporters entered through the {X} gate and left through the {Y} gate
        because of construction work. The match was level until the last
        minute. A precise cross by {A} reached {B}, who headed the ball
        into the net for the winning goal. The official match report
        credited the player who delivered the cross with the sole assist.
        Drew Hart was interviewed after the final whistle.""",
    ),
    (
        ("Meadow Library", "Canal Library"), ("poetry", "history"),
        "Which library refused the donation?",
        "Who declined the offer of the map collection?",
        "The branch unable to accept the maps is the one that refused the offer.",
        """The executor of the estate offered a collection of railway maps
        to two libraries. {A} turned the offer down for lack of storage
        space. The maps were accepted by {B} and are now available to
        visiting researchers. The estate also sent books on {X} to the
        city school and books on {Y} to the local college. No money
        changed hands during the distribution.""",
    ),
    (
        ("Station Delta", "Station Echo"), ("rainfall", "humidity"),
        "Which station relayed the weather bulletin to ships?",
        "Which station forwarded the bulletin it had received from another station?",
        "The relay station receives the original message and forwards it to ships.",
        """Station Delta ran a public tour of its instrument room on the morning of
        the storm. Visitors saw the original weather bulletin with its
        annex listing {X} in the first column and {Y} in the second. The
        bulletin was composed at {B}. From there it went by landline to
        {A}, where an operator read it aloud to the ships in the bay. The
        bulletin contained the morning wind speed and a warning about poor
        visibility.""",
    ),
    (
        ("Elena Shore", "Jules North"), ("Saturday", "Sunday"),
        "Which editor overruled the proposed change to the headline?",
        "Who exercised the veto on the new headline?",
        "The editor with the final say rejected the proposal.",
        """In a retrospective on the front page, two newspaper editors
        described their disagreement. The change to the headline proposed by
        {B} was vetoed by {A}. The original headline appeared in every
        edition. Readers were invited to discuss the front page at a
        workshop on {X} and the sports section at a workshop on {Y}.
        Elena Shore contributed a photograph of the old newsroom to the
        retrospective.""",
    ),
    (
        ("Rowan Blake", "Taylor Grant"), ("apples", "pears"),
        "Whose entry was disqualified from the preserves competition?",
        "Whose entry was disqualified for breaking the labeling rule?",
        "Only the entrant cited for the missing label was disqualified.",
        """The judges admitted the entry submitted by {B} to the final
        round of the preserves competition. The only other finalist, {A},
        was disqualified because one jar lacked a batch label. The rule had
        been circulated to all entrants in advance. In the produce tent,
        the school club sold {X} by the basket and {Y} by the bag. Taylor
        Grant bought a basket for the volunteers at the gate.""",
    ),
    (
        ("Lakeside Trust", "Oak Fund"), ("monthly", "quarterly"),
        "Who is entitled to the interest income from the endowment?",
        "Which organization is the beneficiary of the endowment income?",
        "The trustee must pass all interest to the designated beneficiary.",
        """A copy of the endowment agreement is available at the office of Lakeside
        Trust. The agreement calls for {X} statements to the donor and {Y}
        reports to the board. Under the terms of the endowment, {B} acts
        solely as trustee. It must remit all interest to {A} and may
        retain only the principal in its account. No other organization is
        entitled to the income.""",
    ),
    (
        ("Copper Line", "Pine Line"), ("red", "yellow"),
        "Which route lost its late service under the revised timetable?",
        "From which line was the last departure transferred?",
        "The service moved away from the original route to the other line.",
        """Under the revised timetable, the late service now runs on the
        {B} instead of the {A}. This is the only change to the last
        departures from the central bus station. Both lines still provide
        daytime service every hour. Passengers can find weekday schedules
        on {X} posters and weekend schedules on {Y} posters. The Pine Line
        was the subject of a passenger survey last winter.""",
    ),
    (
        ("Lake Rowan", "Lake Elm"), ("herons", "grebes"),
        "Which lake supplies water to the other lake through the channel?",
        "Which lake lies upstream along the connecting channel?",
        "The lake from which the current flows is upstream.",
        """A depth chart for Lake Elm appears on the last page of the survey report.
        The team recorded {X} on the northern bank of the channel and {Y}
        on the southern bank. The narrow channel carries water in only one
        direction. During the survey, a dye released at the outlet of {A}
        was detected at the inlet of {B} two hours later. The dye was
        harmless and faded before sunset.""",
    ),
    (
        ("Milo West", "Evan Knox"), ("lighting", "sound"),
        "Which performer stood in for the injured dancer?",
        "Who took over the injured dancer's part on opening night?",
        "The substitute performs in place of the injured cast member.",
        """The cast list for opening night was revised after a rehearsal
        injury. {A} stood in for {B}, the injured dancer, throughout the
        performance. The director thanked the understudy at the curtain call
        and announced that the same cast would return the following evening.
        Credits for {X} appeared on the inside cover of the program and
        credits for {Y} on the back. Milo West designed the poster for
        the production.""",
    ),
    (
        ("Raven Press", "Harbor Books"), ("linen", "leather"),
        "Which publisher commissioned the other to print the atlas?",
        "Who placed the order for the atlas print run?",
        "The publisher placing the order engaged the other firm as printer.",
        """Harbor Books arranged an exhibition of the original maps at a nearby
        school. A limited edition of the new atlas bound in {X} will be
        sold alongside a presentation edition bound in {Y}. The atlas was
        printed by {B} at the request of {A}. The publisher that placed
        the order paid for the entire print run in advance. The printer
        delivered all copies to a single warehouse near the railway
        station.""",
    ),
)


def build(root):
    """Return 25 independent synthetic stories. The root argument is unused."""
    result = []
    for i, (answers, neutral, prompt, paraphrase, note, template) in enumerate(_CASES, 1):
        template = " ".join(template.split())
        if any(template.count("{" + tag + "}") != 1 for tag in "ABXY"):
            raise ValueError(f"Invalid edit anchors in case {i}")
        contexts = [template.format(A=answers[j], B=answers[1-j],
                                    X=neutral[k], Y=neutral[1-k])
                    for k in (0, 1) for j in (0, 1)]
        signatures = {(len(c), tuple(sorted(Counter(re.findall(r"\w+|[^\w\s]", c)).items())))
                      for c in contexts}
        if len(signatures) != 1 or len(set(contexts)) != 4:
            raise ValueError(f"Bad permutation in case {i}")
        result.append(dict(id=f"roles-{i:02}", family="roles", source="synthetic",
                           prompt=prompt, paraphrase=paraphrase, answers=list(answers),
                           contexts=contexts, note=note))
    return result
