"""Original two-document English retrieval cases, with two independent claims.

Each record lists subject/code/value triples in the order target, alternative,
target, alternative. Only the routing passage is edited by the experiment.
"""


def _case(n, key, prompt, first, second, routing, evidence):
    triples = [part.split("/") for part in key.split("|")]
    return dict(id=f"move-{n:02d}", prompt=prompt, claims=[first, second],
                subjects=[s for s, _, _ in triples], links=[[k, v] for _, k, v in triples],
                routing=routing, evidence=evidence)


def build():
    return [
        _case(26,
            "The Long Winter/E17/Jules Rami|Black Ice/P43/Arun Shah|Flight Home/B96/Vera Ito|Night Market/S32/Alma Fox",
            "Who designed the sets for Flight Home and The Long Winter at the summer festival?",
            "Jules Rami designed the sets for the festival production of The Long Winter.",
            "The set designer credited for Flight Home at the summer festival was Vera Ito.",
            "Summer festival programme. Rehearsals are under way in both theatres and the courtyard. "
            "For ticket exchanges, quote P43 for Black Ice and B96 for Flight Home. "
            "The two plays share a stage but have separate casts. The Long Winter is listed under E17. "
            "Our last production, Night Market, carries the festival reference S32. Students can collect unsold tickets at six.",
            "Production credits. This year's programme names a single set designer for each show. "
            "The scenery for S32 was designed by Alma Fox. Jules Rami is responsible for the sets of E17. "
            "Our visiting designer Vera Ito took on B96, while P43 went to Arun Shah. "
            "All four designers had the use of the carpentry workshop behind the north stage."),
        _case(27,
            "Minh Dao/K81/Tallinn|Cora Pike/G57/Turin|Alec Reed/Q16/Bergen|May Lau/J34/Porto",
            "Which cities did Minh Dao and Alec Reed fly to on the club trip?",
            "The destination on Minh Dao's flight ticket for the club trip was Tallinn.",
            "Alec Reed flew to Bergen as part of the spring club tour.",
            "The travel club retained boarding passes for its spring tour. Alec Reed travelled on Q16 and May Lau on J34. "
            "Both checked luggage at the group counter. The two other passengers had printed their own passes the previous evening. "
            "Cora Pike took flight G57. The last to board was Minh Dao, a passenger on K81. "
            "All four flights left the same airport without a delay.",
            "Operations desk log for the day of the tour. Flight K81 flew nonstop to Tallinn. "
            "G57 landed in Turin and J34 touched down in Porto shortly after noon local time. "
            "The final arrival notice came from Bergen for Q16. Every service operated as a direct flight. "
            "No onward connections were included on the club tickets."),
        _case(28,
            "Moonlit Road/L92/1924|Dock Workers/A37/1936|Market Day/D65/1908|The Bell Tower/C21/1917",
            "When were the photographs Moonlit Road and Market Day taken?",
            "The year in which the photographer took Moonlit Road was 1924.",
            "Market Day dates from 1908 according to the original photographic records.",
            "A guide to the glass negatives. The museum catalogues each scene by the mark scratched into the lower corner. "
            "The Bell Tower bears the mark C21. The frame marked L92 is Moonlit Road, a study of the old causeway. "
            "The market square appears in Market Day, marked D65. A37 corresponds to Dock Workers. "
            "The new prints will hang together on the east wall.",
            "The photographer's field diary survives in two volumes. Dates beside the negative marks record exposure, not printing. "
            "D65 was exposed in 1908 and A37 in 1936. A second volume identifies the year of C21 as 1917. "
            "The entry for L92 gives 1924. The archive has retained these dates in the exhibition catalogue."),
        _case(29,
            "Hilltop School/R64/butterfly|Grove School/T82/freestyle|Port Academy/M13/backstroke|Orchard School/V47/breaststroke",
            "What strokes did the swimmers from Port Academy and Hilltop School use in their individual races?",
            "The swimmer representing Hilltop School competed in the butterfly event at the meet.",
            "Port Academy sent its swimmer to compete in the individual backstroke race.",
            "District swimming meet. Each school sent one competitor, and each competitor entered a single individual event. "
            "The swimmer from Grove School wore cap T82. Hilltop School registered R64, while Orchard School registered V47. "
            "The remaining cap, M13, belonged to the entrant from Port Academy. A volunteer wrote the cap numbers on the official result cards. "
            "The relay was cancelled because of a timetable clash.",
            "The chief timekeeper returned four individual result cards. Cap R64 appears in the butterfly race. "
            "In the backstroke event the entry was M13. The officials recorded a finish for V47 in breaststroke "
            "and another for T82 in freestyle. All four races were over the same distance. The pool had eight lanes."),
        _case(30,
            "Rio Hall/N74/Urdu|Gale Hall/Z51/Polish|Beacon Hall/F36/Thai|Fern Hall/H89/Greek",
            "Which languages can I study in Rio Hall and Beacon Hall on Friday morning?",
            "The Friday morning class in Rio Hall is a course in Urdu.",
            "You can study Thai in Beacon Hall during the Friday morning session.",
            "Room changes for Friday. On the morning timetable F36 meets in Beacon Hall, across from the canteen. "
            "Students taking Z51 should report to Gale Hall. The lift near the main entrance will be closed until noon. "
            "Please use the garden entrance for H89 in Fern Hall and N74 in Rio Hall. "
            "There is just one class per hall in the morning.",
            "Adult language school course directory. New students can choose between Greek under H89 and Thai under F36. "
            "The two courses accept complete beginners. N74 introduces Urdu, with plenty of practice reading short texts. "
            "The other class, Z51, teaches Polish. All courses take a break midway through the morning. "
            "Students receive a dictionary at the first meeting."),
        _case(31,
            "Rowan Cole/U26/pear tart|Jin Moon/Y48/almond cake|Faith Lott/N59/ginger loaf|Orla Moss/S13/plum pie",
            "What did Rowan Cole and Faith Lott bake for the blind tasting?",
            "The entry that Rowan Cole baked for the tasting was a pear tart.",
            "Faith Lott brought a ginger loaf to the blind tasting competition.",
            "At the parish fair, each baker brought a single homemade entry. The secretary handed Rowan Cole the slip U26. "
            "Orla Moss drew S13 from the jar and placed it beside her dish. Faith Lott drew N59. "
            "The final slip, Y48, went to Jin Moon. The bakers left before the judges entered the hall. "
            "The secretary sealed the list of names in an envelope until the scores were signed.",
            "Blind tasting notes. Our first plate held the ginger loaf, N59. The almond cake was entered under Y48 "
            "and received praise for its light texture. The plum pie on plate S13 needed a little more time in the oven. "
            "We finished with U26, a pear tart. Samples were cut into small pieces for the public after judging."),
        _case(32,
            "South Quay/X67/Larch Island|Pine Landing/B52/Hawk Island|Brick Pier/W41/Shell Island|Queen Wharf/J29/Fern Island",
            "Where do the Sunday boats from Brick Pier and South Quay end their trips?",
            "The Sunday service leaving South Quay ends its journey at Larch Island.",
            "The final stop for passengers departing from Brick Pier on Sunday is Shell Island.",
            "Harbour notice for Sunday. Queen Wharf will handle J29 and Pine Landing will handle B52. "
            "The crossing beside the fish market is closed for repair. Passengers booked on W41 must start from Brick Pier. "
            "The boat operating X67 leaves from South Quay. Only one boat is scheduled from each departure point today. "
            "Day tickets go on sale at eight.",
            "The island timetable lists only the last stop of each run. Shell Island is the terminus for W41. "
            "On B52 the run ends at Hawk Island. Passengers can stay aboard X67 until it reaches Larch Island. "
            "The last stop on J29 is Fern Island. Every boat calls at a wildlife station on the way out. "
            "Return journeys are sold separately."),
        _case(33,
            "Blue Orchard/C72/maple|Sun Wheel/E31/cedar|Singing Bird/W84/walnut|Sunken Boat/T59/birch",
            "What wood did the artist use for Singing Bird and Blue Orchard?",
            "The artist carved Blue Orchard from a single piece of maple.",
            "The sculpture called Singing Bird was carved out of a block of walnut.",
            "Catalogue of carvings. Each sculpture in the collection was carved from a single block of wood. "
            "Blue Orchard has inventory number C72. Nearby stands the smaller Sunken Boat, registered as T59. "
            "Sun Wheel carries the number E31 on the underside of its base. The last object in this room is W84, Singing Bird. "
            "Visitors may borrow a magnifying glass to look at the tool marks.",
            "The conservation workshop has identified the wood in each of the four blocks. "
            "The sample taken from E31 was cedar. A sample from W84 proved to be walnut and the one from C72 was maple. "
            "The pale block numbered T59 was birch. Examination of the end grain settled the last two identifications. "
            "Each sculpture has a thin coating of wax."),
        _case(34,
            "Sam Hill/P54/64|Tina Noor/L87/71|Iris Penn/D39/58|Clem Roy/M26/83",
            "How many points did Sam Hill and Iris Penn score in the archery final?",
            "Sam Hill finished the archery final with a total of 64 points.",
            "The judges awarded Iris Penn a final score of 58 points.",
            "Competitor list for the archery final. The four finalists drew numbered badges in front of the officials. "
            "Iris Penn drew D39 and Sam Hill received P54. Clem Roy wore M26 for the duration of the competition. "
            "The badge marked L87 went to Tina Noor. During the final the target assistants used the badge numbers in place of names. "
            "A practice round preceded the scoring arrows.",
            "Signed results sheet. After all scoring arrows were counted, M26 finished with 83 points. "
            "The judges awarded L87 a total of 71 points and P54 a total of 64 points. "
            "The remaining badge, D39, earned 58 points. These figures are the final totals across all ends. "
            "No points were carried over from qualifying."),
        _case(35,
            "River Steps/V69/Belmont Press|Salt and Snow/H17/Acorn House|Paper Lions/Q84/Peach Books|Lost Sundays/A53/Tern Editions",
            "Who published the first editions of Paper Lions and River Steps?",
            "The first edition of River Steps was published by Belmont Press.",
            "Peach Books issued the original edition of the novel Paper Lions.",
            "A bookseller is assembling a display of first editions of four local novels. Lost Sundays is item A53 in the sale catalogue. "
            "The signed copy of Paper Lions carries the reference Q84. Under reference H17 the reader will find Salt and Snow. "
            "The final novel in the display, River Steps, has reference V69. "
            "The bookseller has placed protective covers on the dust jackets.",
            "A collector inspected the publisher's name on the title page of each first edition. "
            "V69 was published by Belmont Press and A53 by Tern Editions. Acorn House issued H17 in a small print run. "
            "The original publisher listed for Q84 was Peach Books. Later paperback editions were excluded from the inspection."),
        _case(36,
            "Marta Lane/G23/saffron|Owen Finch/Y91/cinnamon|Rob Webb/S76/cardamom|Anya Ross/Z45/nutmeg",
            "Which spices did Rob Webb and Marta Lane each buy at the souk?",
            "The spice that Marta Lane bought at the souk was saffron.",
            "Rob Webb came back from the market with a packet of cardamom.",
            "Our cooking class visited the souk to buy spices for a practical lesson. Each person chose one packet. "
            "Owen Finch paid for Y91 and Anya Ross bought Z45. The receipt for Marta Lane listed G23 as the only purchase. "
            "Rob Webb bought S76 just before the stall closed. We gave the receipts to our tutor and put the packets away for the train journey.",
            "The spice merchant keeps a separate stock ledger for purchases made by visiting students. "
            "A packet of cardamom was sold under S76. The sale recorded as G23 was for saffron. "
            "The other two entries show nutmeg under Z45 and cinnamon under Y91. The merchant also sells small brass measuring spoons."),
        _case(37,
            "Fox Trail/K32/Grey Peak|Mill Trail/P86/Sunset Crag|Coal Track/N41/Pike Hill|Beech Track/R95/Hope Ridge",
            "Which summit does each of the two walks, Fox Trail and Coal Track, reach?",
            "Hikers following Fox Trail reach the summit of Grey Peak on this walk.",
            "The summit reached by Coal Track is the one known as Pike Hill.",
            "Four marked walks begin at the mountain lodge. The map uses N41 for Coal Track and P86 for Mill Trail. "
            "Both turn left beyond the first footbridge. A low wooden post shows K32 next to Fox Trail. "
            "The path marked R95 is Beech Track. The wardens placed a copy of the map on the notice board by the lodge. "
            "Each walk reaches just one summit.",
            "Summit register. The route to Hope Ridge is filed under R95. Grey Peak can be reached by following K32, "
            "and Pike Hill lies at the top of N41. The destination recorded for P86 is Sunset Crag. "
            "All four routes return to the lodge by the same river path. The annual hiking festival takes place in June."),
        _case(38,
            "Dale Farm/B74/Denmark|East Field/J36/Wales|Miller House/F95/Belgium|Kingston Yard/U42/Italy",
            "Where were the bells at Miller House and Dale Farm originally cast?",
            "The original bell at Dale Farm was cast in Denmark according to the foundry records.",
            "The bell installed at Miller House came from a foundry in Belgium.",
            "A survey of historic bells covers four properties, each with a single original bell. "
            "At Dale Farm the surveyor copied the mark B74. East Field had J36 on the inner rim. "
            "The caretaker at Kingston Yard supplied a photograph showing U42. The final visit was to Miller House, where the mark read F95. "
            "Most of these bells are still rung on holidays.",
            "The foundry register gives the country of manufacture by casting mark. F95 came from Belgium. "
            "The small works that made U42 stood in Italy, while the works responsible for B74 stood in Denmark. "
            "J36 was cast in Wales. Two firms have since moved abroad. The register retains their original locations."),
        _case(39,
            "Ava Stone/D28/Room 14|Eli Ward/X94/Room 19|Ida Chen/Z63/Room 22|Leo Green/C57/Room 31",
            "Where should Ava Stone and Ida Chen report for their oral exams?",
            "Ava Stone should go to Room 14 for the oral examination.",
            "The assigned location for Ida Chen's oral exam is Room 22.",
            "Oral examinations begin on Wednesday. Leo Green will use candidate number C57 for the exam. "
            "Ida Chen has been assigned Z63 and Eli Ward will present a card bearing X94. "
            "Ava Stone is registered under D28. Students must check their numbers against the list in the foyer before going upstairs. "
            "The examiners will collect the cards as students enter.",
            "Examination office instructions. Candidates must go directly to their assigned rooms. "
            "D28 should report to Room 14. The examiner in Room 22 expects Z63. "
            "X94 has an appointment in Room 19 and C57 should proceed to Room 31. "
            "Each oral exam takes twenty minutes. A bell marks the start of the first session."),
        _case(40,
            "Golden Fern/T37/Lina Young|Sea Lily/H62/Jamie Drew|Red Kite/P91/Noah Wells|Honey Bee/L43/Tara Frost",
            "Who rode Golden Fern and Red Kite in the novice race?",
            "Lina Young was the jockey on Golden Fern in the novice race.",
            "Red Kite was ridden by Noah Wells during the novice race.",
            "The race card records the horses under the numbers sewn onto their saddlecloths. "
            "Sea Lily carried H62 and Honey Bee carried L43. The horse entered as Red Kite wore P91. "
            "The groom saddling Golden Fern attached T37. All four horses started in the novice race. "
            "The course was dry after a week without rain.",
            "Riders' register for the novice race. Noah Wells rode the horse with saddlecloth P91, and Jamie Drew rode H62. "
            "The mount assigned to Tara Frost bore L43. Completing the field was Lina Young on T37. "
            "The riders weighed in at the same scales after finishing. No replacements were made on race day."),
        _case(41,
            "Winter Fair/M42/lanterns|May Picnic/G68/ribbons|Autumn Walk/U73/kites|Summer Show/V19/flags",
            "What were children making at the Winter Fair and the Autumn Walk workshops?",
            "At the Winter Fair the children made lanterns during the craft workshop.",
            "The craft workshop at the Autumn Walk taught children to make kites.",
            "The village committee booked one craft workshop for each seasonal gathering. The Autumn Walk featured session U73. "
            "The Winter Fair hosted M42 in the converted barn, and the Summer Show hosted V19 in a tent beside the pond. "
            "The tutor recorded session G68 at the May Picnic. The workshops were open to children from every school in the valley.",
            "Craft tutor's yearbook. For G68 we made ribbons from strips of cloth. The children made flags at V19. "
            "We had just enough coloured paper to make lanterns at M42. For U73 we made kites that the children could take home. "
            "Each workshop focused on a single project and included a short break for refreshments."),
        _case(42,
            "Quiet Waters/S52/42 minutes|Last Voyage/N83/56 minutes|Blue Smoke/A46/73 minutes|Down South/K27/88 minutes",
            "How long are Blue Smoke and Quiet Waters in the documentary series?",
            "The documentary Quiet Waters has a running time of 42 minutes.",
            "Blue Smoke runs for 73 minutes in the version prepared for this series.",
            "The local history society gave us a box of four documentaries. The catalogue lists Last Voyage as copy N83. "
            "The label on Quiet Waters reads S52. Down South is stored under K27, and Blue Smoke under A46. "
            "Each copy contains a single complete documentary. The society will screen them on consecutive Thursdays in the assembly hall.",
            "Projectionist's notebook. Running times include all credits but exclude the introductory talk. "
            "The print stored as K27 runs for 88 minutes. A46 lasts 73 minutes and N83 lasts 56 minutes. "
            "The duration of S52 is 42 minutes. A short discussion follows each screening. "
            "The projection equipment was checked before the start of the series."),
        _case(43,
            "Rose Cottage/E64/blue tiles|Hill Cottage/Q83/red bricks|Garden Flat/W26/green marble|Baker Flat/J51/white plaster",
            "What finishes did the decorators use on the fireplaces at Rose Cottage and Garden Flat?",
            "The decorators finished the fireplace at Rose Cottage with blue tiles.",
            "The fireplace in Garden Flat was faced with green marble during the renovation.",
            "The housing trust had a single fireplace refinished in each of four homes. Garden Flat was handled under order W26. "
            "Order J51 belonged to Baker Flat. The decorator at Hill Cottage signed off Q83, while the crew at Rose Cottage closed E64. "
            "The work took place between tenancies. The trust arranged a public tour of the renovated homes in September.",
            "Decorators' completion report. The chosen fireplace finish for E64 was blue tiles. The team used white plaster on J51. "
            "For W26 we installed green marble, and for Q83 we used red bricks. "
            "The client approved all four finishes on inspection. Our invoice for each order includes labour and materials."),
        _case(44,
            "Teal House/F87/chess|Gold House/C63/fencing|Amber House/J72/rowing|Silver House/Y34/cricket",
            "Which tournaments did Amber House and Teal House win on sports day?",
            "Teal House won the chess tournament at the school's sports day.",
            "The team from Amber House took first place in the rowing tournament.",
            "The school ran four tournaments on sports day. Each house carried home a single trophy with an engraved serial number. "
            "The captain of Silver House signed for Y34. Gold House took trophy C63. "
            "The school photographer captured Teal House lifting F87, followed by Amber House accepting J72. "
            "The trophies will go on display in the library until the end of term.",
            "Inventory of tournament trophies. The cup for winning the rowing tournament is J72. "
            "The trophy engraved C63 is awarded for fencing, and the one engraved Y34 goes to the cricket champions. "
            "The winners of the chess tournament receive F87. A local silversmith polishes all the trophies before the awards ceremony."),
        _case(45,
            "Olive Street/L53/Sunday|Bay Street/B39/Thursday|Spice Lane/D71/Tuesday|Round Lane/P87/Monday",
            "On what days do the weekly markets in Spice Lane and Olive Street take place?",
            "The weekly street market on Olive Street is held on Sunday.",
            "Tuesday is the regular day for the outdoor market in Spice Lane.",
            "Town guide to outdoor markets. Each named street hosts a single weekly market. Olive Street appears on the town map as site L53. "
            "Spice Lane is marked D71, two blocks from the public gardens. Bay Street has the site reference B39. "
            "The market in Round Lane occupies site P87. All sites have covered stalls and space to park bicycles.",
            "Trading permits specify one market day per week for each site. The permit for B39 allows trading on Thursday. "
            "Stalls open on Monday at P87 and on Sunday at L53. Vendors assigned to D71 trade on Tuesday. "
            "The hours for every site are eight in the morning until three in the afternoon."),
        _case(46,
            "Cedar Grove/X49/astronomy|North Park/G12/geology|Lime Hill/R38/botany|Swan Lake/V67/zoology",
            "What subjects did the groups from Cedar Grove and Lime Hill study at science camp?",
            "At science camp the group from Cedar Grove studied astronomy for the week.",
            "The pupils from Lime Hill spent their week at science camp studying botany.",
            "Arrivals at the residential science camp. North Park pupils joined study group G12, while Swan Lake pupils joined V67. "
            "A minibus from Cedar Grove brought the members of X49. R38 consisted entirely of pupils from Lime Hill. "
            "Every school sent one group for the full week. The teachers stayed in a separate building near the dining room.",
            "Course assignments. Each group spent the whole week studying a single subject. The tutors taught astronomy to X49 "
            "and botany to R38. The group identified as V67 studied zoology, and G12 studied geology. "
            "The camp provided a workbook for every participant. The final morning was set aside for presentations to parents."),
        _case(47,
            "Sunrise Crew/V24/27 kilometres|Forest Crew/A78/35 kilometres|Cloud Crew/T63/19 kilometres|Lake Crew/N42/46 kilometres",
            "What distances did Cloud Crew and Sunrise Crew cover in the charity ride?",
            "Sunrise Crew covered a distance of 27 kilometres in the charity ride.",
            "The total distance ridden by Cloud Crew during the event was 19 kilometres.",
            "The charity ride used one GPS tracker per team. Cloud Crew collected T63 from the start tent. "
            "Forest Crew checked out A78, while Lake Crew carried N42 on the lead bicycle. "
            "The tracker issued to Sunrise Crew was V24. Each team rode together along its chosen route. "
            "The marshals retrieved every device at the finish line.",
            "Final tracker readings. The distance covered by the team carrying N42 was 46 kilometres. "
            "For V24 the reading was 27 kilometres. The route recorded on A78 measured 35 kilometres, "
            "and the one logged by T63 measured 19 kilometres. Staff removed the warmup laps before calculating these distances."),
        _case(48,
            "Anna Park/H85/violin|Neil West/U37/cello|Milo Wood/C96/flute|Zoe Banks/Y21/trumpet",
            "Which instruments did Anna Park and Milo Wood borrow from the music library?",
            "The instrument Anna Park borrowed from the music library was a violin.",
            "Milo Wood took a flute out on loan from the music library.",
            "Student loan ledger. Each member of the junior orchestra borrowed one instrument for the term. "
            "Zoe Banks signed for Y21 and Milo Wood for C96. Neil West took U37 home after rehearsal. "
            "The librarian handed H85 to Anna Park on the first day of term. "
            "Students received a case and a cleaning cloth with each instrument. Returns are due before the holidays.",
            "Instrument catalogue. The instrument marked U37 is a cello acquired at auction. "
            "The flute has the inventory mark C96 and the trumpet bears Y21. A former pupil donated the violin marked H85. "
            "The school recently paid for repairs to all four instruments. Spare cases are available from the librarian."),
        _case(49,
            "Little Pearl/R76/1872|Sea Dove/P38/1886|Swift Star/W95/1891|Kingfisher/E54/1863",
            "When were the sailing vessels Swift Star and Little Pearl launched?",
            "The sailing vessel Little Pearl was launched in the year 1872.",
            "The records give 1891 as the year Swift Star was launched.",
            "A port historian identified four sailing vessels in a collection of harbour sketches. "
            "The register lists Little Pearl under number R76 and Kingfisher under E54. Sea Dove had the registration mark P38. "
            "The number painted on the stern of Swift Star was W95. A retired pilot donated the sketches to the museum. "
            "Each drawing also carries the artist's initials.",
            "Shipyard register. The launch of W95 took place in 1891. E54 first entered the water in 1863. "
            "The launch year recorded for R76 was 1872, while P38 was launched in 1886. "
            "All four ships were built in the same yard. The dates refer to launching rather than the first commercial voyage."),
        _case(50,
            "Dora Blake/J73/peonies|Seth Ray/N54/dahlias|Ben Cho/L29/tulips|Ruby Wells/K86/roses",
            "What flowers did Ben Cho and Dora Blake each exhibit at the garden show?",
            "Dora Blake entered a display of peonies in the garden show.",
            "The flowers exhibited by Ben Cho at the garden show were tulips.",
            "Garden show entries were anonymous until the judges had left the pavilion. The steward then opened the entry book. "
            "It showed that Seth Ray had entered N54 and Dora Blake had entered J73. "
            "Ben Cho exhibited under L29. The entry marked K86 belonged to Ruby Wells. "
            "Each exhibitor brought one display devoted to a single kind of flower.",
            "A judge's notes from the pavilion. The roses at K86 were beautifully arranged. "
            "The display at L29 consisted of tulips in a shallow bowl. Our next stop was J73, a basket of peonies. "
            "We finished at N54 with a fine display of dahlias. Each exhibitor used a different variety of container."),
    ]
