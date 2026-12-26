"""Authored two-document English interventions. Only the routing document changes."""
import re

# The first two marked fragments exchange the relevant links. The last two
# exchange unrelated links. The document containing both answers is invariant.
CASES = [
("Where was the parcel for Atlas delivered?", "Which destination is recorded for the Atlas shipment?", "Oslo", "Lima",
 "Dispatch sheet. Atlas was given tracking number [K7] and Vega was given [P2]. Two smaller parcels, for Rook and Mica, traveled under [G1] and [B6] respectively. All four records cover the same departure.",
 "Proof of delivery. P2 was signed for in Lima on Friday. The driver took B6 to Rome, then flew home. G1 reached Bern on Thursday. K7 was delivered to Oslo by the local carrier."),
("Who restored the portrait of the mayor?", "Name the conservator who worked on the mayor's portrait.", "Helena Cole", "Robin Shaw",
 "Restoration log. Clock repairs were done in house. Helena Cole restored the artwork numbered 301. Elliot Finn treated item 914. Robin Shaw completed the work on 862. Marta Cruz took care of 537.",
 "Catalogue of paintings. The seascape entered the collection as [862]. The only portrait of the mayor bears accession number [301]. The two still lifes, pears and grapes, carry the numbers [537] and [914]."),
("What material was used for the deck of the west footbridge?", "What is the deck of the western footbridge made of?", "cedar", "granite",
 "Council order. For the decks of the west and east footbridges, the builder must follow specifications [Oak] and [Ash] in that order. The benches near the fountain use drawing [Elm] and the picnic tables use [Pine]. The work was accepted as specified.",
 "Materials register. Drawing Elm calls for recycled plastic. Specification Ash calls for granite blocks on the deck. Specification Oak requires cedar planks. The furnishings in Pine are made of steel."),
("On which day did the dental clinic receive the mobile unit?", "When did the van visit the dental clinic?", "Tuesday", "Friday",
 "Van diary. On Friday the unit visited the building with the purple doors. Its Monday stop had green doors. On Tuesday the van parked at the blue doors. The red doors were Thursday's stop. There was no second visit.",
 "Health campus directory. The building with [purple] doors houses the sleep center. Patients use the [blue] doors for the dental clinic. The optician has [green] doors and the pharmacy has [red] ones."),
("Which laboratory tested the water from Dune Beach?", "Where was the Dune Beach water sample analyzed?", "Westlab", "Baylab",
 "Field notebook. One sealed tube came from each site. The tube from Dune Beach has the label [R15]. We marked the canal sample [J22]. The marsh and hotel pool samples carry [W45] and [F70] respectively.",
 "Chain of custody. Baylab analyzed J22 and sent the report by post. The university ran F70. All work on R15 was performed by Westlab. W45 was destroyed in transit and was never tested."),
("Who owns the patent licensed to Fir Motors?", "Identify the owner of the patent for which Fir Motors holds a license.", "Havel Institute", "Sutton College",
 "Register extract. The Havel Institute owns patent 784. Sutton College holds title to patent 125. Patent 447 belongs to Melrose and patent 290 to Eton. None of the patents has been sold.",
 "Licensing bulletin. Patent [125] was licensed to Devon Tools. Patent [784] was licensed to Fir Motors. Patents [290] and [447] have been licensed to the airport and to the marina, respectively. All licenses remain in force."),
("What instrument did the winner play?", "Which instrument was played by the first prize recipient?", "viola", "oboe",
 "Competition results. First prize went to [Mina] after a second ballot. [Isaac] took the silver medal. There was also an audience award for [Flora] and a travel grant for [Greg]. Each finalist performed on a single instrument.",
 "Program. Greg played the harp. Mina performed a sonata on the viola. Flora presented a work for clarinet. The final recital featured Isaac on the oboe. The judges heard the recitals from behind a screen."),
("What language did the editor of the evening edition translate from?", "From which language did the evening editor translate?", "Polish", "Danish",
 "Translation desk. Nia translated exclusively from Danish during the strike. Carl handled Finnish and Mira took Swedish. Joel translated all his articles from Polish. The assignments applied to both newspapers.",
 "Staff notice during the strike. [Nia] edited the morning edition. The evening editor was [Joel]. The weekend supplement was produced by [Mira]. [Carl] was responsible for the photo desk."),
("Which theater showed the film that earned the jury prize?", "Where was the jury award winner screened?", "The Lyric", "The Majestic",
 "Awards record. This year's jury prize was presented to [Saltwater]. [Daybreak] earned the press award. [Pollen] won for sound and the cinematography prize went to [Bluebird]. Each film had just one screening.",
 "Festival timetable. The Majestic showed Daybreak at noon. Pollen was at The Strand. The Lyric screened Saltwater after the opening dinner. Bluebird played to a full house at The Palace."),
("Which company insured the warehouse on Mason Street?", "Name the insurer for the Mason Street warehouse.", "Amber Mutual", "Civic Cover",
 "Policy archive. Civic Cover issued policy LL8. Other papers include policy ND5 issued by Maple and policy GG9 issued by Fortress. Amber Mutual issued policy VT6, valid for one year.",
 "Warehouse ledger. The property on Mason Street has one active policy, [VT6]. For the other three properties, policy [LL8] covers Lake Street, [ND5] covers Bay Street and [GG9] covers Mill Street."),
("Which color is the uniform of the team that recruited Quinn?", "What color does Quinn's new team wear?", "yellow", "black",
 "Transfers. The [Ravens] recruited Blake. Quinn accepted a contract with the [Falcons]. Toni joined the [Bears] and Pat signed with the [Sharks]. Each team played one game in the first week.",
 "Club handbook. For every game the Falcons wear yellow, the Bears wear red, the Sharks wear white and the Ravens wear black. The league no longer uses alternate uniforms."),
("At what temperature is the sample from the cave stored?", "Give the storage temperature for the cave sample.", "12 degrees", "18 degrees",
 "Facility guide. Cabinet Birch stays at 12 degrees. Cabinet Fern is fixed at 8 degrees. Cabinet Lily is held at 18 degrees. Cabinet Moss remains at 15 degrees. All readings are on the Celsius scale.",
 "Intake card. The sample recovered from the cave was placed in [Birch]. The ridge specimen went into [Lily]. Samples taken near the waterfall and in the valley went into [Fern] and [Moss] respectively. None has moved since."),
("Who conducted the orchestra on the date of the storm?", "Name the conductor for the concert on the day of the storm.", "Ada Lim", "Otto Rose",
 "Weather diary for the four concert dates in April. We recorded fog on the [third] and a storm on the [sixth]. We had clear skies on the [ninth] and light snow on the [twelfth].",
 "Orchestra archive, April. Otto Rose conducted on the third. The sixth was conducted by Ada Lim. Eva Hart conducted on the ninth and Max Day closed the series on the twelfth."),
("What did the potter receive in exchange for the vase?", "Which item was traded to the potter for the vase?", "a blanket", "a mirror",
 "Trade inventory. A parcel with a triangle contains a mirror. A parcel with a circle contains a blanket. The square marks a lamp. A star marks a basket. Every parcel contains one object.",
 "Market book. The printer took the parcel marked with a [triangle]. In return for the vase, the potter received the parcel marked with a [circle]. The baker chose the [star] and the farmer got the [square]."),
("Which station is closest to the courthouse?", "What is the nearest rail stop to the courthouse?", "Highgate", "Riverside",
 "City directory. The different buildings have these addresses. The courthouse stands at [16] Grove Road, the registry office at [42] Grove Road, the museum at [91] Grove Road and the new school at [57] Grove Road.",
 "Railway walking guide for Grove Road. The nearest station to number 42 is Riverside. Use Highgate for number 16. The closest stations to numbers 57 and 91 are Market and Union respectively. Each recommendation is based on the shortest walk."),
("Which journal printed the winning essay?", "Where was the essay chosen as the winner published?", "Lantern", "Meridian",
 "Publication list. The essay signed Reed appeared in Lantern. Quarry carried the article signed Wren. The contribution signed Cedar appeared in Meridian. Autumn was the sole outlet for the essay signed Wolf.",
 "Judges' minutes. The runner-up used the pen name [Cedar]. The winner signed the essay [Reed]. The two honorable mentions went to [Wolf] for style and [Wren] for research. The real names were kept private."),
("Which battery fits the meter used at North Pier?", "What kind of battery is needed by the North Pier meter?", "CR2032", "LR44",
 "Maintenance sheet. North Pier uses meter model [Marlin] and South Pier uses [Dolphin]. The apprentice checked the marina's [Salmon] model and the boatyard's [Urchin] model. All four meters are still installed.",
 "Parts list. The Dolphin requires an LR44 battery. The Urchin uses an AA cell. A CR2032 is the only compatible battery for the Marlin. A Salmon takes two AAA cells. Do not mix parts between models."),
("Which poet wrote the poem read at the wedding?", "Name the author of the poem recited during the wedding.", "Ellen Park", "Omar Hall",
 "Poetry catalogue. The poem Snow is by Cora Li. Ellen Park wrote Orchard. Coast is the work of Omar Hall. Pia May is the author of Candle. These are the only four poems in the booklet.",
 "Family diary. The graduation reading was [Coast]. At the wedding our cousin recited [Orchard]. My niece read [Snow] at the reunion and my brother chose [Candle] for the naming ceremony."),
("How was the injured hiker transported?", "Which means of transport took the hiker away?", "helicopter", "ambulance",
 "Dispatch notes. The call about the injured hiker became incident [771]. The call from a cyclist became incident [664]. The ranger filed [552] for a fallen tree and [118] for a missing dog.",
 "Operations log. The patient in incident 664 left by ambulance. Staff closed incident 552 by noon. A helicopter transported the patient in incident 771. Incident 118 remained open until the evening."),
("What type of grain was in the wagon sent to Port Azure?", "Which grain did the wagon bound for Port Azure carry?", "barley", "millet",
 "Loading slips. The green wagon was filled with rice. The silver wagon carried barley. The yellow wagon held millet. The blue wagon carried wheat. The doors were sealed immediately after loading.",
 "Departure board. The [yellow] wagon went to Stone Bay. The [silver] wagon was sent to Port Azure. [Green] was routed to the mill and [Blue] went to the inland depot."),
("Who supervises the intern assigned to the archive?", "Which supervisor is responsible for the archive intern?", "Rita Yang", "Declan Bell",
 "Department allocations. Intern [Asha] is working in the archive and [Eric] is in the newsroom. [Kim] works for production while [Tom] is with the events office. Each intern has one supervisor.",
 "Human resources register. Declan Bell supervises Eric. Asha reports to Rita Yang. The supervisors of Tom and Kim are Susan West and Martin Lin respectively. All supervision arrangements last through July."),
("Which country made the camera used for the polar expedition?", "Where was the polar expedition's camera manufactured?", "Japan", "Italy",
 "Equipment catalogue. The Vega was made in Japan. The Alto was made in Italy. The Pico was built in Spain. Iceland produced the Solo. The countries listed are the original places of manufacture.",
 "Expedition equipment record. The team used the [Vega] camera at the pole. The [Alto] was on the rainforest trip. [Solo] traveled to the desert and [Pico] went with the divers."),
("On which floor is the office of the attorney for Brook Farm?", "What floor is occupied by Brook Farm's lawyer?", "fourth", "sixth",
 "Client register. The attorney for Lake Farm is [Hall]. Brook Farm has retained [Dale] as its only attorney. Hill Farm works with [Ford] and the River Farm account is managed by [Page].",
 "Directory. Dale has an office on the fourth floor. Ford is on the first floor. Hall occupies the sixth floor, and Page works on the third. Each lawyer maintains just one office in the building."),
("What is the fee for the course taught by Esther?", "How much does enrollment in Esther's course cost?", "85 euros", "60 euros",
 "Price list. The fee for ceramics is 60 euros. Drawing costs 40 euros. Bookbinding costs 85 euros. The fee for weaving is 95 euros. Each fee covers all required materials.",
 "Term catalogue. Esther teaches [bookbinding] this term. Lia teaches [ceramics]. Stefan is leading the class in [drawing] and Tessa teaches [weaving]. Each instructor has a single course."),
("What is the name of the ferry that carried the rescue team?", "Which vessel took the rescue team across the water?", "Morning Star", "Silver Tide",
 "Passenger manifests. The outbound rescue team was booked on crossing [304]. The journalists crossed on [201]. Medical supplies went on [645] and the mail traveled on [783]. All bookings were honored.",
 "Harbor record. Crossing 201 was made by Silver Tide. Crossing 645 used Red Kite. Morning Star completed crossing 304. Blue Crane took crossing 783. No vessels were substituted."),
]


def build(root):
    records = []
    for i, (q, alt, a, b, d1, d2) in enumerate(CASES, 1):
        template = d1 + "\n\n" + d2
        codes = re.findall(r"\[([^]]+)\]", template)
        assert len(set(codes)) == len(codes) == 4
        contexts = []
        for order in ((0,1,2,3),(1,0,2,3),(0,1,3,2),(1,0,3,2)):
            it = iter(codes[k] for k in order)
            contexts.append(re.sub(r"\[([^]]+)\]", lambda m: next(it), template))
        records.append(dict(id=f"links-{i:02}", family="links",source="synthetic",prompt=q,paraphrase=alt,
                            answers=[a,b],contexts=contexts,
                            note=f"The records are joined through {codes[0]} and {codes[1]}. "
                                 f"Swapping {codes[2]} and {codes[3]} leaves the answer unchanged."))
    return records
