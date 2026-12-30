"""Authored two-record localization cases. Indices 0 and 2 are the answer facts.

Each row binds a subject, a record key and its attribute. The routing text only
mentions subjects and keys. The evidence text only mentions keys and attributes.
The formatter expands references, preserving the authored order in each text.
"""


def _case(n, rows, prompt, first, second, routing, evidence):
    fields = {prefix + str(i): value for i, row in enumerate(rows)
              for prefix, value in zip("skv", row)}
    return dict(id=f"move-{n:02d}", subjects=[s for s, _, _ in rows],
                links=[[k, v] for _, k, v in rows],
                prompt=prompt.format_map(fields),
                claims=[first.format_map(fields), second.format_map(fields)],
                routing=routing.format_map(fields), evidence=evidence.format_map(fields))


def build():
    return [
        _case(1, [
            ("Bramble Hill", "Q61", "1.8 degrees"),
            ("Lark Fen", "Q57", "0.6 degrees"),
            ("Silver Quarry", "Q39", "2.3 degrees"),
            ("East Weir", "Q82", "1.2 degrees")],
            "How far above the reference temperature did the {s0} and {s2} instruments read?",
            "The instrument at {s0} read {v0} above the reference temperature.",
            "At {s2}, the sensor reading exceeded the reference temperature by {v2}.",
            "Extract from the weather service inventory. Each station has a single digital thermometer "
            "in a white wooden shelter. {s2} uses {k2} and {s1} uses {k1}. The team on the ridge "
            "recorded {k0} at {s0} after replacing the cracked door. A footpath leads down to "
            "{s3}, where the unit is marked {k3}. No sensors moved during the spring inspection.",
            "Calibration notes for the spring inspection. All differences below are positive, meaning "
            "the reading was above the reference. The initial result for {k1} was {v1}. "
            "After a break to recharge the test equipment, the crew measured an excess of {v3} "
            "on {k3} and {v2} on {k2}. The final comparison, for {k0}, gave {v0}. "
            "The staff use Celsius throughout the service."),

        _case(2, [
            ("Plume", "J78", "48 cores"),
            ("Foam", "J31", "24 cores"),
            ("Vortex", "J93", "96 cores"),
            ("Shell", "J46", "64 cores")],
            "How many processor cores did the cluster give the {s2} and {s0} simulations?",
            "The scheduler allocated {v0} to the simulation called {s0} during the overnight run.",
            "The {s2} simulation received {v2} for its run on the cluster.",
            "The computing office asked each research group to submit one simulation on Friday. "
            "The job ticket for {s1} is {k1}. Submissions for {s2} and {s3} went through "
            "as {k2} and {k3} respectively. A missing input file delayed the registration of "
            "{s0} until evening, when the portal finally returned ticket {k0}. The booking covered "
            "the period from dusk until breakfast.",
            "Friday overnight allocation summary. Jobs ran on the general queue with access to shared "
            "scratch storage. Ticket {k0} received {v0}. The scheduler split a second machine "
            "between {k3}, which had {v3}, and a systems test. Only {v1} went to {k1}. "
            "The allocation for {k2} was {v2}. Pending maintenance had no effect on the published figures."),

        _case(3, [
            ("Clover", "B27", "three chicks"),
            ("Thistle", "B45", "five chicks"),
            ("Sorrel", "B82", "four chicks"),
            ("Marigold", "B19", "two chicks")],
            "What were the Sunday chick counts in the nests of {s0} and {s2}?",
            "On Sunday the observers counted {v0} in the nest belonging to {s0}.",
            "The nest belonging to {s2} contained {v2} at the Sunday count.",
            "Rangers use nicknames for the female birds and small numbered plaques on their nest "
            "boxes. {s3} occupies {k3} this year. After several visits to the edge of the wood, "
            "the team confirmed that {s0} occupies {k0}. The other occupied boxes belong to "
            "{s2} in {k2} and {s1} in {k1}. All four families remained in place through Sunday.",
            "Sunday count sheet. A volunteer checked each occupied box through a camera while a "
            "second volunteer entered the figures. In {k2} they could see {v2}. Box {k1} held "
            "{v1}. The observer recorded {v0} for {k0} and {v3} for {k3}. The ranger reviewed "
            "the video that afternoon to confirm the totals before filing the sheet."),

        _case(4, [
            ("Reed Delta", "T54", "GeoTIFF"),
            ("Barrier Lagoon", "T76", "JPEG"),
            ("Copper Mesa", "T12", "PNG"),
            ("Wind Gap", "T38", "WebP")],
            "In which file formats did the archive supply the images of {s2} and {s0}?",
            "The archive supplied the requested image of {s0} in the {v0} format.",
            "The image of {s2} arrived as a file in the {v2} format.",
            "Coastal change project, release request. Please send one aerial image for each location. "
            "The project office assigned request number {k0} to {s0}. Our surveyor entered "
            "{s1} under {k1} and {s3} under {k3} at the same time. The inland comparison "
            "site, {s2}, appears under {k2}. Payment covers the digital images only. Paper copies "
            "can be ordered from the visitor center.",
            "Export receipts from the archive. Files are listed by request number, with coordinates "
            "in a separate text attachment. A {v3} image fulfilled {k3}. For {k2} staff "
            "sent a {v2} image, and for {k0} the output format was {v0}. The final image "
            "sent under {k1} was in {v1} format. The transfer service retained a checksum "
            "for each item for a week."),

        _case(5, [
            ("Bell Court", "R21", "a broken insulator"),
            ("Elm Row", "R94", "a blown fuse"),
            ("Cedar Walk", "R65", "a loose connector"),
            ("Glen Park", "R83", "a damaged cable")],
            "What fault caused the power outage at {s0}, and what caused the one at {s2}?",
            "The power outage at {s0} was traced to {v0} by the repair crew.",
            "At {s2}, the crew identified {v2} as the cause of the interruption.",
            "Fault desk handover. There were four separate interruptions on the distribution network "
            "over the weekend. Residents of {s1} should quote {k1} when they call. The reference "
            "for {s3} is {k3}, while the loss of supply at {s2} has reference {k2}. "
            "The last call came from the caretaker at {s0} and opened incident {k0}. "
            "Each site is on a different circuit.",
            "Crew closeout report. The findings below give the cause established on site for each "
            "weekend incident. Inspection of {k3} revealed {v3}. We traced {k1} to {v1} "
            "and resolved it before lunch. Our notes for {k0} show {v0}. The cause entered "
            "for {k2} was {v2}. All four circuits passed a load test after the work."),

        _case(6, [
            ("Birch Exchange", "F35", "Coastlink"),
            ("Oak Exchange", "F92", "Northwire"),
            ("Mill Exchange", "F73", "Fiberway"),
            ("Lock Exchange", "F18", "Broadspan")],
            "Who won the fiber installation contracts for {s2} and {s0}?",
            "{v0} won the contract to install fiber at the {s0} site.",
            "The installation contract for {s2} was awarded to the firm {v2}.",
            "A tender was divided into four lots, each covering fiber installation at a single site. "
            "The council has put {s2} in lot {k2}. Work at {s0} comes under lot {k0}. "
            "The schedule also lists {s3} against {k3} and {s1} against {k1}. "
            "Experts from the transport department will review traffic diversions before any trench "
            "work starts. The tender excludes maintenance.",
            "Awards committee minutes. Bids were checked for insurance cover and technical capacity. "
            "The contract for {k2} went to {v2}. After a short discussion the committee gave "
            "{k0} to {v0} and {k1} to {v1}. On the last lot, {k3}, the winning bidder "
            "was {v3}. All awards were signed before the end of the meeting. Notices went out by post."),

        _case(7, [
            ("Greta Moss", "D41", "Geology"),
            ("Arun Day", "D28", "Physics"),
            ("Iris Lowe", "D69", "Economics"),
            ("Leon Fu", "D57", "History")],
            "Which departments are hosting {s0} and {s2} for their research visits?",
            "The department hosting {s0} during the research visit is {v0}.",
            "{s2} has a place in the Department of {v2} for the visit.",
            "Research visitor register. Letters of invitation carry the application number rather than "
            "the name of the host. The office sent {s0} a letter numbered {k0} and sent "
            "{s2} one numbered {k2}. Two further applications were approved at the end of the "
            "week, {k1} for {s1} and {k3} for {s3}. All four visitors have accepted "
            "their invitations for the summer session.",
            "Summer session host allocations. The faculty board assigned application {k1} to "
            "{v1}. The heads of {v3} and {v0} agreed to host the visitors with applications "
            "{k3} and {k0} respectively. The board then placed {k2} in {v2}. "
            "Departments provide desk space and a local contact for each visitor. The central "
            "office handles travel claims and accommodation."),

        _case(8, [
            ("Iron Lily", "P32", "Berth Six"),
            ("Red Kite", "P84", "Berth Two"),
            ("White Gull", "P71", "Berth Nine"),
            ("Sea Plum", "P56", "Berth Four")],
            "Where were the tugs {s2} and {s0} assigned to moor overnight?",
            "The harbor office assigned the tug {s0} to {v0} for the night.",
            "The overnight mooring assigned to the tug {s2} was {v2}.",
            "Arrivals by radio call sign. A low tide delayed several tugs returning to the harbor "
            "after tow work. The watch heard {k3} from {s3}, followed by {k1} from {s1}. "
            "The master of {s0} confirmed the call sign {k0}. {s2} reported in as {k2} "
            "before the harbor launch escorted it through the channel. All vessels arrived before dark.",
            "Overnight assignments issued by the harbor office. Please use the call sign on the "
            "arrival sheet to identify each vessel. {k0} is assigned to {v0}. The pilot "
            "cleared {v2} for {k2} and {v3} for {k3}. The tug calling as {k1} has "
            "{v1} for the night. Fuel deliveries begin after the morning tide."),

        _case(9, [
            ("Dawn Flyer", "M43", "door motor"),
            ("Lake Runner", "M86", "speed sensor"),
            ("Valley Star", "M52", "air filter"),
            ("Bay Express", "M17", "brake valve")],
            "Which part was replaced on the {s0} and which on the {s2}?",
            "The maintenance team fitted a new {v0} on the {s0} train.",
            "On the {s2} train, the component replaced during maintenance was the {v2}.",
            "Depot intake log. The workshops opened one work order for each arriving train. "
            "The {s2} came in under {k2}. The clerk created order {k3} for the {s3} "
            "after a driver reported an intermittent fault. The two sets in the covered siding "
            "were the {s1} with order {k1} and the {s0} with order {k0}.",
            "Parts desk reconciliation. Technicians replaced just one component on each work order "
            "during this shift. Order {k3} used a new {v3} from stock. The replacement on "
            "{k0} was a {v0}, and on {k2} it was an {v2}. We issued a {v1} for "
            "{k1}. The old components have gone to the engineering office for inspection."),

        _case(10, [
            ("June Bell", "G23", "82 percent"),
            ("Golden Rim", "G49", "91 percent"),
            ("Little Gem", "G64", "76 percent"),
            ("Amber Drop", "G85", "68 percent")],
            "What germination rates were measured for the {s2} and {s0} varieties?",
            "The germination rate measured for the {s0} variety was {v0}.",
            "In the germination trial, {v2} of the seeds of the {s2} variety germinated.",
            "The seed bank sent four varieties of tomato to the trials unit in coded paper "
            "envelopes. Staff kept a key in the office. They used {k1} for {s1}, {k0} "
            "for {s0} and {k2} for {s2}. A replacement envelope containing {s3} carried "
            "the code {k3}. Each envelope supplied one hundred seeds. Staff kept the key "
            "sealed until the trial ended.",
            "Germination trial results. The trays stood under lamps in the same room and received "
            "water from a common supply. By the end of the trial {k2} had reached {v2} "
            "germination and {k3} had reached {v3}. The recorded rates for {k0} and {k1} "
            "were {v0} and {v1} respectively. The technician signed the final counts on Friday."),

        _case(11, [
            ("Oriole", "S87", "13 hours"),
            ("Wren", "S53", "21 hours"),
            ("Kestrel", "S32", "17 hours"),
            ("Lapwing", "S64", "26 hours")],
            "How long is one brightness cycle for the stars nicknamed {s0} and {s2}?",
            "A complete brightness cycle for the star nicknamed {s0} lasts approximately {v0}.",
            "The star known to the team as {s2} has a brightness cycle of approximately {v2}.",
            "Guide to the observing list. Team members gave bird names to the variable stars in "
            "the study. The catalogue entry for {s0} is {k0}. Two objects in the western "
            "field, {s3} and {s1}, carry the identifiers {k3} and {k1} respectively. "
            "The team added {s2} under identifier {k2} after the first clear night in March.",
            "Period estimates from the spring campaign. Brightness was measured against two stable "
            "comparison stars in each field. The time between successive peaks was {v1} for "
            "{k1}. A full cycle took {v2} for {k2} and {v3} for {k3}. The period "
            "derived for {k0} was {v0}. Each estimate is rounded to the nearest hour."),

        _case(12, [
            ("Hazel Street", "L53", "Thursday"),
            ("Wharf Lane", "L87", "Sunday"),
            ("Fairview", "L21", "Tuesday"),
            ("Orchard Rise", "L46", "Friday")],
            "On what day of the week can people study late at {s2} and at {s0}?",
            "The {s0} library stays open for late study every {v0} during term.",
            "Students can use the {s2} library for late study on {v2} each week.",
            "Library branch directory. The access system identifies the branch on a visitor pass "
            "by a three-character code. The pass code for {s3} is {k3}. Students visiting "
            "{s2} need {k2} and those visiting {s0} need {k0}. The building on "
            "{s1} issues passes bearing {k1}. Replacement passes are available at any branch.",
            "Late study pilot. Each library will stay open until midnight on one day per week "
            "during term. The weekly schedule gives {v0} to {k0} and {v1} to {k1}. "
            "At {k3} the extended hours apply on {v3}. The late night for {k2} falls "
            "on {v2}. Staff will close the lending desk at the ordinary time."),

        _case(13, [
            ("Herring Lane", "W16", "36 watts"),
            ("Turner Road", "W58", "42 watts"),
            ("Forge Avenue", "W94", "60 watts"),
            ("Church Hill", "W72", "28 watts")],
            "Give the rated power of each new street lamp on {s0} and on {s2}.",
            "Each new street lamp on {s0} has a rated power of {v0}.",
            "The new lamps installed along {s2} are rated at {v2} each.",
            "Street lighting program, contractor handover. All lamps on a given street use one "
            "model from the new range. The crew fitted {k2} on {s2} and {k0} on "
            "{s0}. Work continued uphill with {k3} on {s3}. The last truck delivered "
            "model {k1} for {s1}. The contract allowed reuse of the existing steel poles.",
            "Extract from the product guide for the new range. The listed rating is the input "
            "power of one lamp with its driver. Model {k3} draws {v3} at full output. "
            "The specification for {k2} is {v2}. Two further models are available, {k1} "
            "with a rating of {v1} and {k0} with a rating of {v0}. All accept remote control."),

        _case(14, [
            ("Maple House", "H38", "Nadia Lake"),
            ("Rose Lodge", "H65", "Victor Olsen"),
            ("Willow Court", "H47", "Helen Cross"),
            ("Laurel Hall", "H92", "Jorge Diaz")],
            "Who took the calls about the lifts at {s2} and {s0}?",
            "{v0} took the call reporting a problem with the lift at {s0}.",
            "The call about the lift at {s2} was answered by {v2}.",
            "Housing office summary of morning calls. Tenants reported lift problems in four buildings. "
            "Call {k1} came from {s1} and call {k3} came from {s3}. The duty "
            "officer logged the report from {s0} as {k0}. Just before lunch a resident "
            "at {s2} made the call recorded as {k2}. There was no report of anyone trapped.",
            "Switchboard activity log. The system records the name of the operator who first "
            "answered each call. {v2} picked up {k2}. At the next desk {v0} answered "
            "{k0} before referring it to the duty officer. The entries for {k1} and {k3} "
            "name {v1} and {v3} respectively. All four callers received a reference by text."),

        _case(15, [
            ("Juniper Pass", "X29", "basalt"),
            ("Flint Creek", "X81", "shale"),
            ("Beacon Crag", "X63", "limestone"),
            ("Green Tor", "X47", "granite")],
            "Which rocks were identified in the specimens from {s0} and {s2}?",
            "The geologist identified the specimen collected at {s0} as {v0}.",
            "The rock specimen from {s2} turned out to be {v2}.",
            "Field notebook, autumn traverse. Each stop contributed one hand specimen for the "
            "teaching collection. We wrapped the piece from {s0} in a bag marked {k0}. "
            "The sample from {s1} went into {k1}. The guide carried {k2} from {s2} "
            "and the driver packed {k3} at {s3}. We left the bags sealed on the workbench.",
            "Teaching collection accession notes. The geologist examined fresh faces under a hand "
            "lens and tested small chips where necessary. The piece in bag {k1} is {v1}. "
            "The records list {v3} under {k3} and {v2} under {k2}. Examination of "
            "{k0} confirmed {v0}. The curator kept the printed labels separate until the bags were dry."),

        _case(16, [
            ("Blue Heron", "V72", "North Annex"),
            ("Sand Martin", "V45", "Main Pavilion"),
            ("Grey Plover", "V19", "Garden Hall"),
            ("Rock Dove", "V83", "River Wing")],
            "Which buildings did the organizers assign to teams {s2} and {s0} for rehearsal?",
            "Team {s0} was assigned space in the {v0} for its rehearsal.",
            "The organizers scheduled the rehearsal for team {s2} in the {v2}.",
            "Robotics festival check-in. A team receives one rehearsal session before judging. "
            "The booking slips give session {k3} to {s3} and {k0} to {s0}. The desk "
            "reserved session {k1} for {s1}. The coach of {s2} collected the slip for "
            "session {k2} at noon. Teams may bring one spare robot and a laptop.",
            "Facilities roster for rehearsals. Because the final takes place in the arena, the "
            "practice sessions use separate buildings. Session {k0} occupies the {v0}. The "
            "{v2} is reserved for {k2}. The site manager assigned {k3} to the {v3} "
            "and {k1} to the {v1}. Temporary signs will direct visitors from the car park."),

        _case(17, [
            ("Cobalt", "U84", "45 days"),
            ("Indigo", "U53", "90 days"),
            ("Vermilion", "U26", "30 days"),
            ("Saffron", "U97", "14 days")],
            "How long does the archive retain daily backups of the {s0} and {s2} databases?",
            "Daily backups of the {s0} database stay in the archive for {v0}.",
            "The archive keeps each daily backup of the {s2} database for {v2}.",
            "Data office inventory. Each research database has a retention profile for daily "
            "backups. The {s2} database uses profile {k2}. The records manager applied "
            "{k1} to {s1} and {k3} to {s3} during the migration. The remaining "
            "database, {s0}, uses {k0}. Monthly reports are handled by a separate system.",
            "Archive service guide. Daily copies expire automatically when the retention period "
            "ends. A copy governed by {k1} stays in the archive for {v1}. The period "
            "is {v0} under {k0}. Profile {k3} retains copies for {v3}, while {k2} "
            "retains them for {v2}. The timer starts when the service finishes writing the copy."),

        _case(18, [
            ("Baker Works", "N43", "152 kilograms"),
            ("Talbot Mill", "N87", "168 kilograms"),
            ("King Foundry", "N95", "137 kilograms"),
            ("Moss Yard", "N26", "184 kilograms")],
            "What was the net weight of the material sent by {s2} and by {s0}?",
            "The material sent by {s0} had a net weight of {v0}.",
            "The depot recorded a net weight of {v2} for the shipment from {s2}.",
            "Inbound register for the metal recycling depot. Each supplier sent a single sealed "
            "drum of metal shavings. The driver handed over drum {k1} from {s1} and drum "
            "{k2} from {s2}. A second vehicle carried {k0} from {s0}. The delivery "
            "from {s3} was the drum stamped {k3}. All drums went to the same weighing station.",
            "Weighing station printout. Figures exclude the empty drum and lid. The net weight "
            "entered against {k2} is {v2}. The clerk verified {v1} for {k1} after a second "
            "reading. The two remaining entries show {v3} for {k3} and {v0} for {k0}. "
            "The scale was checked with a test weight before the depot opened."),

        _case(19, [
            ("Elder School", "A62", "a rain garden"),
            ("Bridge School", "A27", "a bike shelter"),
            ("Meadow School", "A93", "a wildlife pond"),
            ("Brook School", "A48", "a compost station")],
            "Which projects won funding at {s0} and {s2}?",
            "The grant awarded to {s0} will pay for {v0} on school grounds.",
            "{s2} secured funding to build {v2} through the grant program.",
            "Education office grant register. Each school was allowed to put forward one proposal "
            "for improvements to its grounds. The register pairs {s0} with application {k0} "
            "and {s2} with application {k2}. The head of {s3} signed {k3}. The "
            "application from {s1} arrived by courier and was entered as {k1}. All four were eligible.",
            "Grants panel decisions. The panel awarded full funding to the four projects listed "
            "here. Project {k3} will provide {v3}. The plan under {k0} calls for {v0}. "
            "The panel approved {v1} for {k1} and {v2} for {k2}. Volunteers may help "
            "with construction once the spring term ends. Finance staff will check receipts in October."),

        _case(20, [
            ("Orion", "C72", "Alpine Metrology"),
            ("Sextant", "C86", "Prairie Instruments"),
            ("Compass", "C15", "Frost Testing"),
            ("Meridian", "C49", "Pacific Standards")],
            "Who issued the current calibration certificates for the {s2} and {s0} survey units?",
            "{v0} issued the current calibration certificate for the {s0} survey unit.",
            "The current certificate for the {s2} survey unit came from {v2}.",
            "Fleet manager notes. Each survey unit carries the number of its current calibration "
            "certificate on a label under the handle. I copied {k0} from {s0} and {k3} "
            "from {s3}. My colleague checked the other pair and found {k2} on {s2} "
            "and {k1} on {s1}. Cases and tripods have separate inventory records.",
            "Certificate index for the current year. Original signed copies are available from "
            "the issuing companies. Certificate {k2} was issued by {v2}. The entry for "
            "{k3} names {v3} as the issuer. The records office received certificate {k1} "
            "from its issuer {v1} and certificate {k0} from its issuer {v0}. The next review "
            "falls due in December."),

        _case(21, [
            ("Aspen Saddle", "Y71", "124 centimeters"),
            ("High Basin", "Y92", "157 centimeters"),
            ("Raven Crest", "Y36", "109 centimeters"),
            ("Long Meadow", "Y58", "138 centimeters")],
            "What snow depths were recorded at {s0} and {s2} at noon?",
            "The snow at {s0} was {v0} deep at the noon reading.",
            "The noon reading at {s2} showed a snow depth of {v2}.",
            "Winter survey route. The team visited the marked stakes in the following order. "
            "They started at {s1} with stake {k1} and crossed to {s0} for {k0}. "
            "The route then led past stake {k3} at {s3} before reaching {k2} at "
            "{s2}. A camera at each stake provides a daily photograph for the bulletin.",
            "Noon bulletin from the snow survey. Images were clear enough to read all four scales. "
            "The depth at {k3} was {v3}, while the image for {k1} showed {v1}. "
            "The other measurements came to {v2} at {k2} and {v0} at {k0}. A fresh "
            "layer fell later in the day and will appear in the next bulletin."),

        _case(22, [
            ("West Gate", "E16", "bone"),
            ("Lower Terrace", "E38", "glass"),
            ("South Steps", "E92", "bronze"),
            ("Deep Well", "E65", "ivory")],
            "What were the beads from {s2} and {s0} made of?",
            "The bead recovered from the {s0} excavation area was made of {v0}.",
            "Analysis identified {v2} as the material of the bead from {s2}.",
            "Excavation daybook. One bead was recovered from each of four areas. The find from "
            "{s2} was placed in tray {k2}. A student brought the bead from {s0} to "
            "the finds tent in tray {k0}. Trays {k1} and {k3} contain the beads found "
            "at {s1} and {s3} respectively. The team drew the locations on a site plan.",
            "Finds specialist report. We examined each bead under magnification and recorded "
            "the material against its tray number. Tray {k0} held a bead made of {v0}. "
            "The bead from {k3} was {v3}. Further examination identified {v2} in {k2} "
            "and {v1} in {k1}. The curator photographed every piece beside a scale before storage."),

        _case(23, [
            ("Harbor Loop", "Z54", "Orchid Depot"),
            ("Airport Link", "Z73", "Summit Depot"),
            ("Museum Shuttle", "Z16", "Junction Depot"),
            ("Campus Circle", "Z82", "Quay Depot")],
            "At which depots did the buses on the {s0} and {s2} routes recharge last night?",
            "The bus running the {s0} route recharged at {v0} last night.",
            "Last night the vehicle serving the {s2} route recharged at {v2}.",
            "Electric bus pilot. Each route ran with a single vehicle yesterday. Vehicle {k2} "
            "covered the {s2} and {k3} operated the {s3}. A dispatcher assigned vehicle "
            "{k0} to the {s0} for both shifts. The driver on the {s1} signed out "
            "vehicle {k1}. No substitutions were made before the end of service.",
            "Overnight charging log. All vehicles recharged after yesterday's final passenger trip. "
            "The team at {v0} plugged in vehicle {k0} just before midnight. Vehicle {k2} "
            "used the charger at {v2}. Crews at {v1} and {v3} charged vehicles {k1} "
            "and {k3} respectively. Drivers collected the buses before the first departure this morning."),

        _case(24, [
            ("Linden Textiles", "K62", "a bolt seal"),
            ("Otter Tools", "K87", "a padlock seal"),
            ("Union Paper", "K13", "a cable seal"),
            ("Castle Glass", "K39", "a strip seal")],
            "What type of seal was fitted to the container from {s2} and to the one from {s0}?",
            "The inspection crew fitted {v0} to the container from {s0}.",
            "The container sent by {s2} was secured with {v2} after inspection.",
            "Inland terminal manifest. A short reference identifies each container during inspection. "
            "We used {k3} for the container shipped by {s3}. The consignments from {s1} "
            "and {s2} received {k1} and {k2} respectively. The truck from {s0} arrived "
            "at the end of the shift carrying the container entered as {k0}. Each shipment occupied one container.",
            "Inspection crew report. We fitted one new seal to each container after examining the "
            "cargo. The crew used {v1} for {k1} and {v0} for {k0}. The supervisor "
            "recorded {v2} against {k2}. Container {k3} left the inspection area with "
            "{v3}. The driver of each truck received a printed record of the seal number."),

        _case(25, [
            ("Market Square", "T87", "nine votes"),
            ("Beacon Road", "T36", "six votes"),
            ("Lion Park", "T65", "eight votes"),
            ("Holly Street", "T29", "seven votes")],
            "How many board members voted in favor of the proposals for {s0} and {s2}?",
            "The proposal for {s0} received {v0} in favor at the board meeting.",
            "Board members cast {v2} in support of the proposal for {s2}.",
            "Planning board agenda. Each location has a separate proposal for an outdoor seating "
            "area. The clerk placed the proposal for {s3} under motion {k3}. The proposal "
            "for {s2} is motion {k2}. The other motions cover {s1} under {k1} and "
            "{s0} under {k0}. Photographs of the locations are available at the town office.",
            "Recorded decisions at the planning board meeting. Eleven members attended. Each cast "
            "one vote on every motion. The clerk counted {v0} in favor of {k0} and "
            "{v1} in favor of {k1}. Support for {k2} came to {v2}. The result "
            "for {k3} was {v3} in favor. No member abstained during the session."),
    ]
