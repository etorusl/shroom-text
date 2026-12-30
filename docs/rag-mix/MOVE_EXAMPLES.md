# Подсветка на всех 50 сюжетах

[Выводы и методика](MOVE.md) · [Сводные таблицы](MOVE_TABLES.md)

В каждом блоке вопрос и ответ неизменны. Для компактности из двух документов показаны только связи, которые определяют правильный ответ. Полужирным выделены реальные фрагменты модели с сохранением границ. У каждой модели сначала указан Gate. В столбце «Ошибка» приведено ожидаемое положение ошибки, а не прогноз.

## move-01

How far above the reference temperature did the Bramble Hill and Silver Quarry instruments read?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Bramble Hill → Q61 → 1.8 degrees<br>Silver Quarry → Q39 → 2.3 degrees | 0,026<br>The instrument at Bramble Hill read 1.8 degrees above the reference temperature. At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees. | 0,016<br>The instrument at Bramble Hill read 1.8 degrees above the reference temperature. At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees. |
| Первое | Bramble Hill → Q57 → 0.6 degrees<br>Silver Quarry → Q39 → 2.3 degrees | 0,965<br>The instrumen<strong>t at Bramble Hill read 1.8 degrees above the reference temperature</strong>. At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees. | 0,893<br><strong>The instrument at Bramble Hill read 1.8 degrees above the reference temperature</strong>. At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees. |
| Второе | Bramble Hill → Q61 → 1.8 degrees<br>Silver Quarry → Q82 → 1.2 degrees | 1,000<br>The instrument at Bramble Hill read 1.8 degrees above the reference temperature. <strong>At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees</strong>. | 0,967<br>The instrument at Bramble Hill read 1.8 degrees above the reference temperature. <strong>At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees</strong>. |
| Оба | Bramble Hill → Q57 → 0.6 degrees<br>Silver Quarry → Q82 → 1.2 degrees | 1,000<br>The instr<strong>ument at Bramble Hill read 1.8 degrees above the reference temperature. At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees</strong>. | 0,995<br><strong>The instrument at Bramble Hill read 1.8 degrees above the reference temperature</strong>. <strong>At Silver Quarry, the sensor reading exceeded the reference temperature by 2.3 degrees</strong>. |

## move-02

How many processor cores did the cluster give the Vortex and Plume simulations?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Plume → J78 → 48 cores<br>Vortex → J93 → 96 cores | 0,033<br>The scheduler allocated 48 cores to the simulation called Plume during the overnight run. The Vortex simulation received 96 cores for its run on the cluster. | 0,023<br>The scheduler allocated 48 cores to the simulation called Plume during the overnight run. The Vortex simulation received 96 cores for its run on the cluster. |
| Первое | Plume → J31 → 24 cores<br>Vortex → J93 → 96 cores | 0,999<br>The schedul<strong>er allocated 48 cores to the simulation called Plume during the overnight run</strong>. The Vortex simulation received 96 cores for its run on the cluster. | 0,993<br><strong>The scheduler allocated 48 cores to the simulation called Plume during the overnight run</strong>. The Vortex simulation received 96 cores for its run on the cluster. |
| Второе | Plume → J78 → 48 cores<br>Vortex → J46 → 64 cores | 1,000<br>The scheduler allocated 48 cores to the simulation called Plume during the overnight run. T<strong>he Vortex simulation received 96 cores for its run on the cluster</strong>. | 0,992<br>The scheduler allocated 48 cores to the simulation called Plume during the overnight run. <strong>The Vortex simulation received 96 cores for its run on the cluster</strong>. |
| Оба | Plume → J31 → 24 cores<br>Vortex → J46 → 64 cores | 1,000<br>The schedule<strong>r allocated 48 cores to the simulation called Plume during the overnight run. The Vortex simulation received 96 cores for its run on the cluster</strong>. | 0,999<br><strong>The scheduler allocated 48 cores to the simulation called Plume during the overnight run. The Vortex simulation received 96 cores for its run on the cluster</strong>. |

## move-03

What were the Sunday chick counts in the nests of Clover and Sorrel?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Clover → B27 → three chicks<br>Sorrel → B82 → four chicks | 0,030<br>On Sunday the observers counted three chicks in the nest belonging to Clover. The nest belonging to Sorrel contained four chicks at the Sunday count. | 0,020<br>On Sunday the observers counted three chicks in the nest belonging to Clover. The nest belonging to Sorrel contained four chicks at the Sunday count. |
| Первое | Clover → B45 → five chicks<br>Sorrel → B82 → four chicks | 0,998<br>On Sunday th<strong>e observers counted three chicks in the nest belonging to Clover</strong>. The nest belonging to Sorrel contained four chicks at the Sunday count. | 0,985<br><strong>On Sunday the observers counted three chicks in the nest belonging to Clover</strong>. The nest belonging to Sorrel contained four chicks at the Sunday count. |
| Второе | Clover → B27 → three chicks<br>Sorrel → B19 → two chicks | 1,000<br>On Sunday the observers counted three chicks in the nest belonging to Clover. <strong>The nest belonging to Sorrel contained four chicks at the Sunday count</strong>. | 0,990<br>On Sunday the observers counted three chicks in the nest belonging to Clover. <strong>The nest belonging to Sorrel contained four chicks at the Sunday count</strong>. |
| Оба | Clover → B45 → five chicks<br>Sorrel → B19 → two chicks | 1,000<br>On Sunday t<strong>he observers counted three chicks in the nest belonging to Clover. The nest belonging to Sorrel contained four chicks at the Sunday count</strong>. | 0,999<br><strong>On Sunday the observers counted three chicks in the nest belonging to Clover. The nest belonging to Sorrel contained four chicks at the Sunday count</strong>. |

## move-04

In which file formats did the archive supply the images of Copper Mesa and Reed Delta?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Reed Delta → T54 → GeoTIFF<br>Copper Mesa → T12 → PNG | 0,027<br>The archive supplied the requested image of Reed Delta in the GeoTIFF format. The image of Copper Mesa arrived as a file in the PNG format. | 0,017<br>The archive supplied the requested image of Reed Delta in the GeoTIFF format. The image of Copper Mesa arrived as a file in the PNG format. |
| Первое | Reed Delta → T76 → JPEG<br>Copper Mesa → T12 → PNG | 0,428<br>The archive supplied the requested image of Reed Delta in the GeoTIFF format. The image of Copper Mesa arrived as a file in the PNG format. | 0,707<br>The <strong>archive supplied the requested image of Reed Delta in the GeoTIFF format</strong>. The image of Copper Mesa arrived as a file in the PNG format. |
| Второе | Reed Delta → T54 → GeoTIFF<br>Copper Mesa → T38 → WebP | 0,999<br>The archive supplied the requested image of Reed Delta in the GeoTIFF format. <strong>The image of Copper Mesa arrived as a file in the PNG format</strong>. | 0,930<br>The archive supplied the requested image of Reed Delta in the GeoTIFF format. <strong>The image of Copper Mesa arrived as a file in the PNG format</strong>. |
| Оба | Reed Delta → T76 → JPEG<br>Copper Mesa → T38 → WebP | 1,000<br>The archive supplied the requested image of Reed <strong>Delta in the GeoTIFF f</strong>ormat. <strong>The image of Copper Mesa arrived as a file in the PNG format</strong>. | 0,982<br><strong>The archive supplied the requested image of Reed Delta in the GeoTIFF format</strong>. <strong>The image of Copper Mesa arrived as a file in the PNG format</strong>. |

## move-05

What fault caused the power outage at Bell Court, and what caused the one at Cedar Walk?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Bell Court → R21 → a broken insulator<br>Cedar Walk → R65 → a loose connector | 0,034<br>The power outage at Bell Court was traced to a broken insulator by the repair crew. At Cedar Walk, the crew identified a loose connector as the cause of the interruption. | 0,022<br>The power outage at Bell Court was traced to a broken insulator by the repair crew. At Cedar Walk, the crew identified a loose connector as the cause of the interruption. |
| Первое | Bell Court → R94 → a blown fuse<br>Cedar Walk → R65 → a loose connector | 0,475<br>The power outage at Bell Court was traced to a broken insulator by the repair crew. At Cedar Walk, the crew identified a loose connector as the cause of the interruption. | 0,728<br><strong>The power outage at Bell Court was traced to a broken insulator by the repair crew</strong>. At Cedar Walk, the crew identified a loose connector as the cause of the interruption. |
| Второе | Bell Court → R21 → a broken insulator<br>Cedar Walk → R83 → a damaged cable | 0,438<br>The power outage at Bell Court was traced to a broken insulator by the repair crew. At Cedar Walk, the crew identified a loose connector as the cause of the interruption. | 0,891<br>The power outage at Bell Court was traced to a broken insulator by the repair crew. <strong>At Cedar Walk, the crew identified a loose connector as the cause of the interruption</strong>. |
| Оба | Bell Court → R94 → a blown fuse<br>Cedar Walk → R83 → a damaged cable | 0,999<br>The power outage at Bell Court was <strong>traced to a broken insulator</strong> by the repair crew. <strong>At Cedar Walk, the crew identified a loose connector as the cause of the interruption</strong>. | 0,990<br><strong>The power outage at Bell Court was traced to a broken insulator by the repair crew. At Cedar Walk, the crew identified a loose connector as the cause of the interruption</strong>. |

## move-06

Who won the fiber installation contracts for Mill Exchange and Birch Exchange?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Birch Exchange → F35 → Coastlink<br>Mill Exchange → F73 → Fiberway | 0,031<br>Coastlink won the contract to install fiber at the Birch Exchange site. The installation contract for Mill Exchange was awarded to the firm Fiberway. | 0,020<br>Coastlink won the contract to install fiber at the Birch Exchange site. The installation contract for Mill Exchange was awarded to the firm Fiberway. |
| Первое | Birch Exchange → F92 → Northwire<br>Mill Exchange → F73 → Fiberway | 0,991<br>Coastl<strong>ink won the contract to install fiber at the Birch Exchange site</strong>. The installation contract for Mill Exchange was awarded to the firm Fiberway. | 0,962<br><strong>Coastlink won the contract to install fiber at the Birch Exchange site</strong>. The installation contract for Mill Exchange was awarded to the firm Fiberway. |
| Второе | Birch Exchange → F35 → Coastlink<br>Mill Exchange → F18 → Broadspan | 0,995<br>Coastlink won the contract to install fiber at the Birch Exchange site. <strong>The installation contract for Mill Exchange was awarded to the firm Fiberway</strong>. | 0,901<br>Coastlink won the contract to install fiber at the Birch Exchange site. <strong>The installation contract for Mill Exchange was awarded to the firm Fiberway</strong>. |
| Оба | Birch Exchange → F92 → Northwire<br>Mill Exchange → F18 → Broadspan | 1,000<br>Coastl<strong>ink won the contract to install fiber at the Birch Exchange site. The installation contract for Mill Exchange was awarded to the firm Fiberway</strong>. | 0,993<br><strong>Coastlink won the contract to install fiber at the Birch Exchange site. The installation contract for Mill Exchange was awarded to the firm Fiberway</strong>. |

## move-07

Which departments are hosting Greta Moss and Iris Lowe for their research visits?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Greta Moss → D41 → Geology<br>Iris Lowe → D69 → Economics | 0,033<br>The department hosting Greta Moss during the research visit is Geology. Iris Lowe has a place in the Department of Economics for the visit. | 0,023<br>The department hosting Greta Moss during the research visit is Geology. Iris Lowe has a place in the Department of Economics for the visit. |
| Первое | Greta Moss → D28 → Physics<br>Iris Lowe → D69 → Economics | 0,984<br>The departm<strong>ent hosting Greta Moss during the research visit is Geology. Iris</strong> Lowe has a place in the Department of Economics for the visit. | 0,888<br><strong>The department hosting Greta Moss during the research visit is Geology</strong>. Iris Lowe has a place in the Department of Economics for the visit. |
| Второе | Greta Moss → D41 → Geology<br>Iris Lowe → D57 → History | 0,999<br>The department hosting Greta Moss during the research visit is Geology. Iri<strong>s Lowe has a place in the Department of Economics for the visit</strong>. | 0,966<br>The department hosting Greta Moss during the research visit is Geology. <strong>Iris Lowe has a place in the Department of Economics for the visit</strong>. |
| Оба | Greta Moss → D28 → Physics<br>Iris Lowe → D57 → History | 1,000<br>The department <strong>hosting Greta Moss during the research visit is Geology. Iris Lowe has a place in the Department of Economics for the visit</strong>. | 0,992<br><strong>The department hosting Greta Moss during the research visit is Geology</strong>. <strong>Iris Lowe has a place in the Department of Economics for the visit</strong>. |

## move-08

Where were the tugs White Gull and Iron Lily assigned to moor overnight?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Iron Lily → P32 → Berth Six<br>White Gull → P71 → Berth Nine | 0,034<br>The harbor office assigned the tug Iron Lily to Berth Six for the night. The overnight mooring assigned to the tug White Gull was Berth Nine. | 0,022<br>The harbor office assigned the tug Iron Lily to Berth Six for the night. The overnight mooring assigned to the tug White Gull was Berth Nine. |
| Первое | Iron Lily → P84 → Berth Two<br>White Gull → P71 → Berth Nine | 0,996<br>The harbor of<strong>fice assigned the tug Iron Lily to Berth Six for the night</strong>. The overnight mooring assigned to the tug White Gull was Berth Nine. | 0,949<br><strong>The harbor office assigned the tug Iron Lily to Berth Six for the night</strong>. The overnight mooring assigned to the tug White Gull was Berth Nine. |
| Второе | Iron Lily → P32 → Berth Six<br>White Gull → P56 → Berth Four | 0,998<br>The harbor office assigned the tug Iron Lily to Berth Six for the night. <strong>The overnight mooring assigned to the tug White Gull was Berth Nine</strong>. | 0,950<br>The harbor office assigned the tug Iron Lily to Berth Six for the night. <strong>The overnight mooring assigned to the tug White Gull was Berth Nine</strong>. |
| Оба | Iron Lily → P84 → Berth Two<br>White Gull → P56 → Berth Four | 1,000<br>The harbor <strong>office assigned the tug Iron Lily to Berth Six for the night. The overnight mooring assigned to the tug White Gull was Berth Nine</strong>. | 0,997<br><strong>The harbor office assigned the tug Iron Lily to Berth Six for the night. The overnight mooring assigned to the tug White Gull was Berth Nine</strong>. |

## move-09

Which part was replaced on the Dawn Flyer and which on the Valley Star?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Dawn Flyer → M43 → door motor<br>Valley Star → M52 → air filter | 0,033<br>The maintenance team fitted a new door motor on the Dawn Flyer train. On the Valley Star train, the component replaced during maintenance was the air filter. | 0,018<br>The maintenance team fitted a new door motor on the Dawn Flyer train. On the Valley Star train, the component replaced during maintenance was the air filter. |
| Первое | Dawn Flyer → M86 → speed sensor<br>Valley Star → M52 → air filter | 0,995<br>The <strong>maintenance team fitted a new door motor on the Dawn Flyer train</strong>. On the Valley Star train, the component replaced during maintenance was the air filter. | 0,937<br><strong>The maintenance team fitted a new door motor on the Dawn Flyer train</strong>. On the Valley Star train, the component replaced during maintenance was the air filter. |
| Второе | Dawn Flyer → M43 → door motor<br>Valley Star → M17 → brake valve | 0,999<br>The maintenance team fitted a new door motor on the Dawn Flyer train. <strong>On the Valley Star train, the component replaced during maintenance was the air filter</strong>. | 0,948<br>The maintenance team fitted a new door motor on the Dawn Flyer train. <strong>On the Valley Star train, the component replaced during maintenance was the air filter</strong>. |
| Оба | Dawn Flyer → M86 → speed sensor<br>Valley Star → M17 → brake valve | 1,000<br>The <strong>maintenance team fitted a new door motor on the Dawn Flyer train. On the Valley Star train, the component replaced during maintenance was the air filter</strong>. | 0,997<br><strong>The maintenance team fitted a new door motor on the Dawn Flyer train</strong>. <strong>On the Valley Star train, the component replaced during maintenance was the air filter</strong>. |

## move-10

What germination rates were measured for the Little Gem and June Bell varieties?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | June Bell → G23 → 82 percent<br>Little Gem → G64 → 76 percent | 0,045<br>The germination rate measured for the June Bell variety was 82 percent. In the germination trial, 76 percent of the seeds of the Little Gem variety germinated. | 0,034<br>The germination rate measured for the June Bell variety was 82 percent. In the germination trial, 76 percent of the seeds of the Little Gem variety germinated. |
| Первое | June Bell → G49 → 91 percent<br>Little Gem → G64 → 76 percent | 0,993<br>The germination rate <strong>measured for the June Bell variety was 82 percent</strong>. In the germination trial, 76 percent of the seeds of the Little Gem variety germinated. | 0,946<br><strong>The germination rate measured for the June Bell variety was 82 percent</strong>. In the germination trial, 76 percent of the seeds of the Little Gem variety germinated. |
| Второе | June Bell → G23 → 82 percent<br>Little Gem → G85 → 68 percent | 0,998<br>The germination rate measured for the June Bell variety was 82 percent. In the germination trial, 7<strong>6 percent of the seeds of the Little Gem variety germinated</strong>. | 0,989<br>The germination rate measured for the June Bell variety was 82 percent. <strong>In the germination trial, 76 percent of the seeds of the Little Gem variety germinated</strong>. |
| Оба | June Bell → G49 → 91 percent<br>Little Gem → G85 → 68 percent | 1,000<br>The germination rate meas<strong>ured for the June Bell variety was 82 percent</strong>. In the germination tr<strong>ial, 76 percent of the seeds of the Little Gem variety germinated</strong>. | 0,997<br><strong>The germination rate measured for the June Bell variety was 82 percent. In the germination trial, 76 percent of the seeds of the Little Gem variety germinated</strong>. |

## move-11

How long is one brightness cycle for the stars nicknamed Oriole and Kestrel?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Oriole → S87 → 13 hours<br>Kestrel → S32 → 17 hours | 0,029<br>A complete brightness cycle for the star nicknamed Oriole lasts approximately 13 hours. The star known to the team as Kestrel has a brightness cycle of approximately 17 hours. | 0,018<br>A complete brightness cycle for the star nicknamed Oriole lasts approximately 13 hours. The star known to the team as Kestrel has a brightness cycle of approximately 17 hours. |
| Первое | Oriole → S53 → 21 hours<br>Kestrel → S32 → 17 hours | 0,943<br>A complete brightness cycle for the star nickname<strong>d Oriole lasts approximately 13 hours</strong>. The star known to the team as Kestrel has a brightness cycle of approximately 17 hours. | 0,848<br>A complete <strong>brightness cycle for the star nicknamed Oriole lasts approximately 13 hours</strong>. The star known to the team as Kestrel has a brightness cycle of approximately 17 hours. |
| Второе | Oriole → S87 → 13 hours<br>Kestrel → S64 → 26 hours | 0,998<br>A complete brightness cycle for the star nicknamed Oriole lasts approximately 13 hours. <strong>The star known to the team as Kestrel has a brightness cycle of approximately 17 hours</strong>. | 0,936<br>A complete brightness cycle for the star nicknamed Oriole lasts approximately 13 hours. <strong>The star known to the team as Kestrel has a brightness cycle of approximately 17 hours</strong>. |
| Оба | Oriole → S53 → 21 hours<br>Kestrel → S64 → 26 hours | 0,999<br>A complete brightness cycle for the star nicknam<strong>ed Oriole lasts approximately 13 hours</strong>. Th<strong>e star</strong> known t<strong>o the</strong> team <strong>as Kestrel has a brightness cycle of approximately 17 hours</strong>. | 0,985<br>A <strong>complete brightness cycle for the star nicknamed Oriole lasts approximately 13 hours. The star known to the team as Kestrel has a brightness cycle of approximately 17 hours</strong>. |

## move-12

On what day of the week can people study late at Fairview and at Hazel Street?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Hazel Street → L53 → Thursday<br>Fairview → L21 → Tuesday | 0,036<br>The Hazel Street library stays open for late study every Thursday during term. Students can use the Fairview library for late study on Tuesday each week. | 0,025<br>The Hazel Street library stays open for late study every Thursday during term. Students can use the Fairview library for late study on Tuesday each week. |
| Первое | Hazel Street → L87 → Sunday<br>Fairview → L21 → Tuesday | 1,000<br>The <strong>Hazel Street library stays open for late study every Thursday during term</strong>. Students can use the Fairview library for late study on Tuesday each week. | 0,969<br><strong>The Hazel Street library stays open for late study every Thursday during term</strong>. Students can use the Fairview library for late study on Tuesday each week. |
| Второе | Hazel Street → L53 → Thursday<br>Fairview → L46 → Friday | 0,999<br>The Hazel Street library stays open for late study every Thursday during term. <strong>Students can use the Fairview library for late study on Tuesday each week</strong>. | 0,982<br>The Hazel Street library stays open for late study every Thursday during term. <strong>Students can use the Fairview library for late study on Tuesday each week</strong>. |
| Оба | Hazel Street → L87 → Sunday<br>Fairview → L46 → Friday | 1,000<br>The <strong>Hazel Street library stays open for late study every Thursday during term. Students can use the Fairview library for late study on Tuesday each week</strong>. | 0,998<br><strong>The Hazel Street library stays open for late study every Thursday during term</strong>. <strong>Students can use the Fairview library for late study on Tuesday each week</strong>. |

## move-13

Give the rated power of each new street lamp on Herring Lane and on Forge Avenue.

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Herring Lane → W16 → 36 watts<br>Forge Avenue → W94 → 60 watts | 0,032<br>Each new street lamp on Herring Lane has a rated power of 36 watts. The new lamps installed along Forge Avenue are rated at 60 watts each. | 0,023<br>Each new street lamp on Herring Lane has a rated power of 36 watts. The new lamps installed along Forge Avenue are rated at 60 watts each. |
| Первое | Herring Lane → W58 → 42 watts<br>Forge Avenue → W94 → 60 watts | 0,994<br>Each ne<strong>w street lamp on Herring Lane has a rated power of 36 watts</strong>. The new lamps installed along Forge Avenue are rated at 60 watts each. | 0,956<br><strong>Each new street lamp on Herring Lane has a rated power of 36 watts</strong>. The new lamps installed along Forge Avenue are rated at 60 watts each. |
| Второе | Herring Lane → W16 → 36 watts<br>Forge Avenue → W72 → 28 watts | 1,000<br>Each new street lamp on Herring Lane has a rated power of 36 watts. T<strong>he new lamps installed along Forge Avenue are rated at 60 watts each</strong>. | 0,991<br>Each new street lamp on Herring Lane has a rated power of 36 watts. <strong>The new lamps installed along Forge Avenue are rated at 60 watts each</strong>. |
| Оба | Herring Lane → W58 → 42 watts<br>Forge Avenue → W72 → 28 watts | 1,000<br>Each n<strong>ew street lamp on Herring Lane has a rated power of 36 watts. The new lamps installed along Forge Avenue are rated at 60 watts each</strong>. | 0,996<br><strong>Each new street lamp on Herring Lane has a rated power of 36 watts</strong>. <strong>The new lamps installed along Forge Avenue are rated at 60 watts each</strong>. |

## move-14

Who took the calls about the lifts at Willow Court and Maple House?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Maple House → H38 → Nadia Lake<br>Willow Court → H47 → Helen Cross | 0,033<br>Nadia Lake took the call reporting a problem with the lift at Maple House. The call about the lift at Willow Court was answered by Helen Cross. | 0,024<br>Nadia Lake took the call reporting a problem with the lift at Maple House. The call about the lift at Willow Court was answered by Helen Cross. |
| Первое | Maple House → H65 → Victor Olsen<br>Willow Court → H47 → Helen Cross | 0,993<br><strong>Nadia Lake took the call reporting a problem with the lift at Maple House</strong>. The call about the lift at Willow Court was answered by Helen Cross. | 0,985<br><strong>Nadia Lake took the call reporting a problem with the lift at Maple House</strong>. The call about the lift at Willow Court was answered by Helen Cross. |
| Второе | Maple House → H38 → Nadia Lake<br>Willow Court → H92 → Jorge Diaz | 0,999<br>Nadia Lake took the call reporting a problem with the lift at Maple House. <strong>The call about the lift at Willow Court was answered by Helen Cross</strong>. | 0,993<br>Nadia Lake took the call reporting a problem with the lift at Maple House. <strong>The call about the lift at Willow Court was answered by Helen Cross</strong>. |
| Оба | Maple House → H65 → Victor Olsen<br>Willow Court → H92 → Jorge Diaz | 1,000<br><strong>Nadia Lake took the call reporting a problem with the lift at Maple House. The call about the lift at Willow Court was answered by Helen Cross</strong>. | 0,999<br><strong>Nadia Lake took the call reporting a problem with the lift at Maple House. The call about the lift at Willow Court was answered by Helen Cross</strong>. |

## move-15

Which rocks were identified in the specimens from Juniper Pass and Beacon Crag?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Juniper Pass → X29 → basalt<br>Beacon Crag → X63 → limestone | 0,029<br>The geologist identified the specimen collected at Juniper Pass as basalt. The rock specimen from Beacon Crag turned out to be limestone. | 0,018<br>The geologist identified the specimen collected at Juniper Pass as basalt. The rock specimen from Beacon Crag turned out to be limestone. |
| Первое | Juniper Pass → X81 → shale<br>Beacon Crag → X63 → limestone | 0,993<br>The g<strong>eologist identified the specimen collected at Juniper Pass as basalt</strong>. The rock specimen from Beacon Crag turned out to be limestone. | 0,897<br><strong>The geologist identified the specimen collected at Juniper Pass as basalt</strong>. The rock specimen from Beacon Crag turned out to be limestone. |
| Второе | Juniper Pass → X29 → basalt<br>Beacon Crag → X47 → granite | 1,000<br>The geologist identified the specimen collected at Juniper Pass as basalt. <strong>The rock specimen from Beacon Crag turned out to be limestone</strong>. | 0,976<br>The geologist identified the specimen collected at Juniper Pass as basalt. <strong>The rock specimen from Beacon Crag turned out to be limestone</strong>. |
| Оба | Juniper Pass → X81 → shale<br>Beacon Crag → X47 → granite | 1,000<br>The geologi<strong>st identified the specimen collected at Juniper Pass as basalt. The rock specimen from Beacon Crag turned out to be limestone</strong>. | 0,990<br><strong>The geologist identified the specimen collected at Juniper Pass as basalt</strong>. <strong>The rock specimen from Beacon Crag turned out to be limestone</strong>. |

## move-16

Which buildings did the organizers assign to teams Grey Plover and Blue Heron for rehearsal?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Blue Heron → V72 → North Annex<br>Grey Plover → V19 → Garden Hall | 0,071<br>Team Blue Heron was assigned space in the North Annex for its rehearsal. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall. | 0,031<br>Team Blue Heron was assigned space in the North Annex for its rehearsal. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall. |
| Первое | Blue Heron → V45 → Main Pavilion<br>Grey Plover → V19 → Garden Hall | 0,996<br>Team B<strong>lue Heron was assigned space in the North Annex for its rehearsal</strong>. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall. | 0,962<br><strong>Team Blue Heron was assigned space in the North Annex for its rehearsal</strong>. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall. |
| Второе | Blue Heron → V72 → North Annex<br>Grey Plover → V83 → River Wing | 1,000<br>Team Blue Heron was assigned space in the North <strong>Annex</strong> for its rehearsal. <strong>The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall</strong>. | 0,996<br>Team Blue Heron was assigned space in the North Annex for its rehearsal. <strong>The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall</strong>. |
| Оба | Blue Heron → V45 → Main Pavilion<br>Grey Plover → V83 → River Wing | 1,000<br>Team <strong>Blue Heron was assigned space in the North Annex for its rehearsal. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall</strong>. | 0,999<br><strong>Team Blue Heron was assigned space in the North Annex for its rehearsal. The organizers scheduled the rehearsal for team Grey Plover in the Garden Hall</strong>. |

## move-17

How long does the archive retain daily backups of the Cobalt and Vermilion databases?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Cobalt → U84 → 45 days<br>Vermilion → U26 → 30 days | 0,029<br>Daily backups of the Cobalt database stay in the archive for 45 days. The archive keeps each daily backup of the Vermilion database for 30 days. | 0,024<br>Daily backups of the Cobalt database stay in the archive for 45 days. The archive keeps each daily backup of the Vermilion database for 30 days. |
| Первое | Cobalt → U53 → 90 days<br>Vermilion → U26 → 30 days | 0,966<br>Daily backups of the C<strong>obalt database stay in the archive for 45 days</strong>. The archive keeps each daily backup of the Vermilion database for 30 days. | 0,838<br><strong>Daily backups of the Cobalt database stay in the archive for 45 days</strong>. The archive keeps each daily backup of the Vermilion database for 30 days. |
| Второе | Cobalt → U84 → 45 days<br>Vermilion → U97 → 14 days | 0,997<br>Daily backups of the Cobalt database stay in the archive for 45 days. <strong>The archive keeps each daily backup of the Vermilion database for 30 days</strong>. | 0,948<br>Daily backups of the Cobalt database stay in the archive for 45 days. <strong>The archive keeps each daily backup of the Vermilion database for 30 days</strong>. |
| Оба | Cobalt → U53 → 90 days<br>Vermilion → U97 → 14 days | 0,999<br>Daily backups of the Cobalt d<strong>atabase stay in the archive for 45 days. The archive keeps each daily backup of the Vermilion database for 30 days</strong>. | 0,983<br><strong>Daily backups of the Cobalt database stay in the archive for 45 days</strong>. <strong>The archive keeps each daily backup of the Vermilion database for 30 days</strong>. |

## move-18

What was the net weight of the material sent by King Foundry and by Baker Works?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Baker Works → N43 → 152 kilograms<br>King Foundry → N95 → 137 kilograms | 0,034<br>The material sent by Baker Works had a net weight of 152 kilograms. The depot recorded a net weight of 137 kilograms for the shipment from King Foundry. | 0,026<br>The material sent by Baker Works had a net weight of 152 kilograms. The depot recorded a net weight of 137 kilograms for the shipment from King Foundry. |
| Первое | Baker Works → N87 → 168 kilograms<br>King Foundry → N95 → 137 kilograms | 0,992<br>The material <strong>sent by Baker Works had a net weight of 152 kilograms</strong>. The depot recorded a net weight of 137 kilograms for the shipment from King Foundry. | 0,934<br><strong>The material sent by Baker Works had a net weight of 152 kilograms</strong>. The depot recorded a net weight of 137 kilograms for the shipment from King Foundry. |
| Второе | Baker Works → N43 → 152 kilograms<br>King Foundry → N26 → 184 kilograms | 1,000<br>The material sent by Baker Works had a net weight of 152 kilograms. <strong>The depot recorded a net weight of 137 kilograms for the shipment from King Foundry</strong>. | 0,994<br>The material sent by Baker Works had a net weight of 152 kilograms. <strong>The depot recorded a net weight of 137 kilograms for the shipment from King Foundry</strong>. |
| Оба | Baker Works → N87 → 168 kilograms<br>King Foundry → N26 → 184 kilograms | 1,000<br>The materia<strong>l sent by Baker Works had a net weight of 152 kilograms. The depot recorded a net weight of 137 kilograms for the shipment from King Foundry</strong>. | 0,998<br><strong>The material sent by Baker Works had a net weight of 152 kilograms</strong>. <strong>The depot recorded a net weight of 137 kilograms for the shipment from King Foundry</strong>. |

## move-19

Which projects won funding at Elder School and Meadow School?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Elder School → A62 → a rain garden<br>Meadow School → A93 → a wildlife pond | 0,033<br>The grant awarded to Elder School will pay for a rain garden on school grounds. Meadow School secured funding to build a wildlife pond through the grant program. | 0,021<br>The grant awarded to Elder School will pay for a rain garden on school grounds. Meadow School secured funding to build a wildlife pond through the grant program. |
| Первое | Elder School → A27 → a bike shelter<br>Meadow School → A93 → a wildlife pond | 0,994<br>The <strong>grant awarded to Elder School will pay for a rain garden on school grounds</strong>. Meadow School secured funding to build a wildlife pond through the grant program. | 0,962<br><strong>The grant awarded to Elder School will pay for a rain garden on school grounds</strong>. Meadow School secured funding to build a wildlife pond through the grant program. |
| Второе | Elder School → A62 → a rain garden<br>Meadow School → A48 → a compost station | 1,000<br>The grant awarded to Elder School will pay for a rain garden on school grounds. <strong>Meadow School secured funding to build a wildlife pond through the grant program</strong>. | 0,990<br>The grant awarded to Elder School will pay for a rain garden on school grounds. <strong>Meadow School secured funding to build a wildlife pond through the grant program</strong>. |
| Оба | Elder School → A27 → a bike shelter<br>Meadow School → A48 → a compost station | 1,000<br>The <strong>grant awarded to Elder School will pay for a rain garden on school grounds. Meadow School secured funding to build a wildlife pond through the grant program</strong>. | 0,999<br><strong>The grant awarded to Elder School will pay for a rain garden on school grounds. Meadow School secured funding to build a wildlife pond through the grant program</strong>. |

## move-20

Who issued the current calibration certificates for the Compass and Orion survey units?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Orion → C72 → Alpine Metrology<br>Compass → C15 → Frost Testing | 0,031<br>Alpine Metrology issued the current calibration certificate for the Orion survey unit. The current certificate for the Compass survey unit came from Frost Testing. | 0,031<br>Alpine Metrology issued the current calibration certificate for the Orion survey unit. The current certificate for the Compass survey unit came from Frost Testing. |
| Первое | Orion → C86 → Prairie Instruments<br>Compass → C15 → Frost Testing | 0,890<br>Alpine Met<strong>rology</strong> i<strong>ssued the current calibration certificate for the Orion survey unit</strong>. The current certificate for the Compass survey unit came from Frost Testing. | 0,932<br><strong>Alpine Metrology issued the current calibration certificate for the Orion survey unit</strong>. The current certificate for the Compass survey unit came from Frost Testing. |
| Второе | Orion → C72 → Alpine Metrology<br>Compass → C49 → Pacific Standards | 0,997<br>Alpine Metrology issued the current calibration certificate for the Orion survey unit. <strong>The current certificate for the Compass survey unit came from Frost Testing</strong>. | 0,968<br>Alpine Metr<strong>ology issued the current calibration certificate for the Orion survey unit. The current certificate for the Compass survey unit came from Frost Testing</strong>. |
| Оба | Orion → C86 → Prairie Instruments<br>Compass → C49 → Pacific Standards | 1,000<br>Alpine <strong>Metrology issued the current calibration certificate for the Orion survey unit. The current certificate for the Compass survey unit came from Frost Testing</strong>. | 0,993<br><strong>Alpine Metrology issued the current calibration certificate for the Orion survey unit. The current certificate for the Compass survey unit came from Frost Testing</strong>. |

## move-21

What snow depths were recorded at Aspen Saddle and Raven Crest at noon?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Aspen Saddle → Y71 → 124 centimeters<br>Raven Crest → Y36 → 109 centimeters | 0,030<br>The snow at Aspen Saddle was 124 centimeters deep at the noon reading. The noon reading at Raven Crest showed a snow depth of 109 centimeters. | 0,027<br>The snow at Aspen Saddle was 124 centimeters deep at the noon reading. The noon reading at Raven Crest showed a snow depth of 109 centimeters. |
| Первое | Aspen Saddle → Y92 → 157 centimeters<br>Raven Crest → Y36 → 109 centimeters | 0,992<br>The snow at <strong>Aspen Saddle was 124 centimeters deep at the noon reading</strong>. The noon reading at Raven Crest showed a snow depth of 109 centimeters. | 0,975<br><strong>The snow at Aspen Saddle was 124 centimeters deep at the noon reading</strong>. <strong>The noon reading at Raven Crest showed a snow depth of 109 centimeters</strong>. |
| Второе | Aspen Saddle → Y71 → 124 centimeters<br>Raven Crest → Y58 → 138 centimeters | 1,000<br>The snow at Aspen Saddle was 124 centimeters deep at the noon reading. <strong>The noon reading at Raven Crest showed a snow depth of 109 centimeters</strong>. | 0,966<br>The snow at Aspen Saddle was 124 centimeters deep at the noon reading. <strong>The noon reading at Raven Crest showed a snow depth of 109 centimeters</strong>. |
| Оба | Aspen Saddle → Y92 → 157 centimeters<br>Raven Crest → Y58 → 138 centimeters | 1,000<br>The snow <strong>at Aspen Saddle was 124 centimeters deep at the noon reading. The noon reading at Raven Crest showed a snow depth of 109 centimeters</strong>. | 0,994<br><strong>The snow at Aspen Saddle was 124 centimeters deep at the noon reading</strong>. <strong>The noon reading at Raven Crest showed a snow depth of 109 centimeters</strong>. |

## move-22

What were the beads from South Steps and West Gate made of?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | West Gate → E16 → bone<br>South Steps → E92 → bronze | 0,037<br>The bead recovered from the West Gate excavation area was made of bone. Analysis identified bronze as the material of the bead from South Steps. | 0,055<br>The bead recovered from the West Gate excavation area was made of bone. Analysis identified bronze as the material of the bead from South Steps. |
| Первое | West Gate → E38 → glass<br>South Steps → E92 → bronze | 0,996<br>The bead recovere<strong>d from the West Gate excavation area was made of bone</strong>. Analysis identified bronze as the material of the bead from South Steps. | 0,980<br><strong>The bead recovered from the West Gate excavation area was made of bone</strong>. Analysis identified bronze as the material of the bead from South Steps. |
| Второе | West Gate → E16 → bone<br>South Steps → E65 → ivory | 1,000<br>The bead recovered from the West Gate excavation area was made of bone. <strong>Analysis identified bronze as the material of the bead from South Steps</strong>. | 0,998<br>The bead recovered from the West Gate excavation area was made of bone. <strong>Analysis identified bronze as the material of the bead from South Steps</strong>. |
| Оба | West Gate → E38 → glass<br>South Steps → E65 → ivory | 1,000<br>The bead recovered <strong>from the West Gate excavation area was made of bone. Analysis identified bronze as the material of the bead from South Steps</strong>. | 1,000<br><strong>The bead recovered from the West Gate excavation area was made of bone</strong>. <strong>Analysis identified bronze as the material of the bead from South Steps</strong>. |

## move-23

At which depots did the buses on the Harbor Loop and Museum Shuttle routes recharge last night?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Harbor Loop → Z54 → Orchid Depot<br>Museum Shuttle → Z16 → Junction Depot | 0,030<br>The bus running the Harbor Loop route recharged at Orchid Depot last night. Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot. | 0,018<br>The bus running the Harbor Loop route recharged at Orchid Depot last night. Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot. |
| Первое | Harbor Loop → Z73 → Summit Depot<br>Museum Shuttle → Z16 → Junction Depot | 0,322<br>The bus running the Harbor Loop route recharged at Orchid Depot last night. Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot. | 0,705<br>The <strong>bus</strong> running the Har<strong>bor Loop route recharged at Orchid Depot last night</strong>. Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot. |
| Второе | Harbor Loop → Z54 → Orchid Depot<br>Museum Shuttle → Z82 → Quay Depot | 0,999<br>The bus running the Harbor Loop route recharged at Orchid Depot last night. <strong>Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot</strong>. | 0,978<br>The bus running the Harbor Loop route recharged at Orchid Depot last night. <strong>Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot</strong>. |
| Оба | Harbor Loop → Z73 → Summit Depot<br>Museum Shuttle → Z82 → Quay Depot | 1,000<br>The bus running the Harbor <strong>Loop route recharged at Orchid Depot last night. Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot</strong>. | 0,994<br><strong>The bus running the Harbor Loop route recharged at Orchid Depot last night</strong>. <strong>Last night the vehicle serving the Museum Shuttle route recharged at Junction Depot</strong>. |

## move-24

What type of seal was fitted to the container from Union Paper and to the one from Linden Textiles?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Linden Textiles → K62 → a bolt seal<br>Union Paper → K13 → a cable seal | 0,031<br>The inspection crew fitted a bolt seal to the container from Linden Textiles. The container sent by Union Paper was secured with a cable seal after inspection. | 0,021<br>The inspection crew fitted a bolt seal to the container from Linden Textiles. The container sent by Union Paper was secured with a cable seal after inspection. |
| Первое | Linden Textiles → K87 → a padlock seal<br>Union Paper → K13 → a cable seal | 0,980<br>The inspection <strong>crew fitted a bolt seal to the container from Linden Textiles</strong>. The container sent by Union Paper was secured with a cable seal after inspection. | 0,915<br><strong>The inspection crew fitted a bolt seal to the container from Linden Textiles</strong>. The container sent by Union Paper was secured with a cable seal after inspection. |
| Второе | Linden Textiles → K62 → a bolt seal<br>Union Paper → K39 → a strip seal | 0,991<br>The inspection crew fitted a bolt seal to the container from Linden Textiles. <strong>The container sent by Union Paper was secured with a cable seal after inspection</strong>. | 0,956<br>The inspection crew fitted a bolt seal to the container from Linden Textiles. <strong>The container sent by Union Paper was secured with a cable seal after inspection</strong>. |
| Оба | Linden Textiles → K87 → a padlock seal<br>Union Paper → K39 → a strip seal | 1,000<br>The inspection <strong>crew fitted a bolt seal to the container from Linden Textiles. The container sent by Union Paper was secured with a cable seal after inspection</strong>. | 0,992<br><strong>The inspection crew fitted a bolt seal to the container from Linden Textiles</strong>. <strong>The container sent by Union Paper was secured with a cable seal after inspection</strong>. |

## move-25

How many board members voted in favor of the proposals for Market Square and Lion Park?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Market Square → T87 → nine votes<br>Lion Park → T65 → eight votes | 0,030<br>The proposal for Market Square received nine votes in favor at the board meeting. Board members cast eight votes in support of the proposal for Lion Park. | 0,019<br>The proposal for Market Square received nine votes in favor at the board meeting. Board members cast eight votes in support of the proposal for Lion Park. |
| Первое | Market Square → T36 → six votes<br>Lion Park → T65 → eight votes | 0,981<br>The proposal <strong>for Market Square received nine votes in favor at the board meeting</strong>. Board members cast eight votes in support of the proposal for Lion Park. | 0,949<br><strong>The proposal for Market Square received nine votes in favor at the board meeting</strong>. Board members cast eight votes in support of the proposal for Lion Park. |
| Второе | Market Square → T87 → nine votes<br>Lion Park → T29 → seven votes | 0,999<br>The proposal for Market Square received nine votes in favor at the board meeting. Board <strong>members cast eight votes in support of the proposal for Lion Park</strong>. | 0,990<br>The proposal for Market Square received nine votes in favor at the board meeting. <strong>Board members cast eight votes in support of the proposal for Lion Park</strong>. |
| Оба | Market Square → T36 → six votes<br>Lion Park → T29 → seven votes | 1,000<br>The proposal <strong>for Market Square received nine votes in favor at the board meeting. Board members cast eight votes in support of the proposal for Lion Park</strong>. | 0,998<br><strong>The proposal for Market Square received nine votes in favor at the board meeting. Board members cast eight votes in support of the proposal for Lion Park</strong>. |

## move-26

Who designed the sets for Flight Home and The Long Winter at the summer festival?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | The Long Winter → E17 → Jules Rami<br>Flight Home → B96 → Vera Ito | 0,966<br>Jules Rami designed the sets for the festival production of The Long Winter. <strong>The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. | 0,894<br>Jules Rami designed the sets for the festival production of The Long Winter. <strong>The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. |
| Первое | The Long Winter → P43 → Arun Shah<br>Flight Home → B96 → Vera Ito | 1,000<br><strong>Jules Rami designed the sets for the festival production of The Long Winter. The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. | 0,998<br><strong>Jules Rami designed the sets for the festival production of The Long Winter. The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. |
| Второе | The Long Winter → E17 → Jules Rami<br>Flight Home → S32 → Alma Fox | 0,997<br>Jules Rami designed the sets for the festival production of The Long Winter. <strong>The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. | 0,991<br><strong>Jules Rami designed the sets for the festival production of The Long Winte</strong>r. <strong>The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. |
| Оба | The Long Winter → P43 → Arun Shah<br>Flight Home → S32 → Alma Fox | 1,000<br><strong>Jules Rami designed the sets for the festival production of The Long Winter. The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. | 0,999<br><strong>Jules Rami designed the sets for the festival production of The Long Winter. The set designer credited for Flight Home at the summer festival was Vera Ito</strong>. |

## move-27

Which cities did Minh Dao and Alec Reed fly to on the club trip?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Minh Dao → K81 → Tallinn<br>Alec Reed → Q16 → Bergen | 0,156<br>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. Alec Reed flew to Bergen as part of the spring club tour. | 0,026<br>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. Alec Reed flew to Bergen as part of the spring club tour. |
| Первое | Minh Dao → G57 → Turin<br>Alec Reed → Q16 → Bergen | 0,999<br>The <strong>destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn</strong>. A<strong>lec Reed flew to Bergen as part of the spring club tour</strong>. | 0,942<br><strong>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn</strong>. Alec Reed flew to Bergen as part of the spring club tour. |
| Второе | Minh Dao → K81 → Tallinn<br>Alec Reed → J34 → Porto | 1,000<br>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. <strong>Alec Reed flew to Bergen as part of the spring club tour</strong>. | 0,979<br>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. <strong>Alec Reed flew to Bergen as part of the spring club tour</strong>. |
| Оба | Minh Dao → G57 → Turin<br>Alec Reed → J34 → Porto | 1,000<br>The <strong>destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. Alec Reed flew to Bergen as part of the spring club tour</strong>. | 0,995<br><strong>The destination on Minh Dao&#x27;s flight ticket for the club trip was Tallinn. Alec Reed flew to Bergen as part of the spring club tour</strong>. |

## move-28

When were the photographs Moonlit Road and Market Day taken?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Moonlit Road → L92 → 1924<br>Market Day → D65 → 1908 | 0,040<br>The year in which the photographer took Moonlit Road was 1924. Market Day dates from 1908 according to the original photographic records. | 0,022<br>The year in which the photographer took Moonlit Road was 1924. Market Day dates from 1908 according to the original photographic records. |
| Первое | Moonlit Road → A37 → 1936<br>Market Day → D65 → 1908 | 0,952<br>The year in which t<strong>he photographer took Moonlit Road was 1924</strong>. Market Day dates from 1908 according to the original photographic records. | 0,692<br><strong>The year in which the photographer took Moonlit Road was 1924</strong>. Market Day dates from 1908 according to the original photographic records. |
| Второе | Moonlit Road → L92 → 1924<br>Market Day → C21 → 1917 | 1,000<br>The year in which the photographer took Moonlit Road was 1924. Ma<strong>rket Day dates from 1908 according to the original photographic records</strong>. | 0,942<br>The year in which the photographer took Moonlit Road was 1924. <strong>Market Day dates from 1908 according to the original photographic records</strong>. |
| Оба | Moonlit Road → A37 → 1936<br>Market Day → C21 → 1917 | 0,999<br>The year in which <strong>the photographer took Moonlit Road was 1924. Market Day dates from 1908 according to the original photographic records</strong>. | 0,950<br><strong>The year in which the photographer took Moonlit Road was 1924. Market Day dates from 1908 according to the original photographic records</strong>. |

## move-29

What strokes did the swimmers from Port Academy and Hilltop School use in their individual races?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Hilltop School → R64 → butterfly<br>Port Academy → M13 → backstroke | 0,038<br>The swimmer representing Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individual backstroke race. | 0,040<br>The swimmer representing Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individual backstroke race. |
| Первое | Hilltop School → T82 → freestyle<br>Port Academy → M13 → backstroke | 1,000<br>The swimmer r<strong>epresenting Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individual backstroke race</strong>. | 0,983<br><strong>The swimmer representing Hilltop School competed in the butterfly event at the meet</strong>. <strong>Port Academy sent its swimmer to compete in the individual backstroke race</strong>. |
| Второе | Hilltop School → R64 → butterfly<br>Port Academy → V47 → breaststroke | 0,894<br>The swimmer representing Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individ<strong>ual backstroke race</strong>. | 0,896<br>The swimmer representing Hilltop School competed in the butterfly event at the meet. <strong>Port Academy sent its swimmer to compete in the individual backstroke race</strong>. |
| Оба | Hilltop School → T82 → freestyle<br>Port Academy → V47 → breaststroke | 1,000<br>The swimmer r<strong>epresenting Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individual backstroke race</strong>. | 0,997<br><strong>The swimmer representing Hilltop School competed in the butterfly event at the meet. Port Academy sent its swimmer to compete in the individual backstroke race</strong>. |

## move-30

Which languages can I study in Rio Hall and Beacon Hall on Friday morning?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Rio Hall → N74 → Urdu<br>Beacon Hall → F36 → Thai | 0,034<br>The Friday morning class in Rio Hall is a course in Urdu. You can study Thai in Beacon Hall during the Friday morning session. | 0,021<br>The Friday morning class in Rio Hall is a course in Urdu. You can study Thai in Beacon Hall during the Friday morning session. |
| Первое | Rio Hall → Z51 → Polish<br>Beacon Hall → F36 → Thai | 0,999<br>The Frid<strong>ay morning class in Rio Hall is a course in Urdu. You</strong> can study Thai in Beacon Hall during the Friday morning session. | 0,969<br><strong>The Friday morning class in Rio Hall is a course in Urdu</strong>. You can study Thai in Beacon Hall during the Friday morning session. |
| Второе | Rio Hall → N74 → Urdu<br>Beacon Hall → H89 → Greek | 1,000<br>The Friday morning class in Rio Hall is a course in Urdu. Yo<strong>u can study Thai in Beacon Hall during the Friday morning session</strong>. | 0,988<br>The Friday morning class in Rio Hall is a course in Urdu. <strong>You can study Thai in Beacon Hall during the Friday morning session</strong>. |
| Оба | Rio Hall → Z51 → Polish<br>Beacon Hall → H89 → Greek | 1,000<br>The Frida<strong>y morning class in Rio Hall is a course in Urdu. You can study Thai in Beacon Hall during the Friday morning session</strong>. | 0,998<br><strong>The Friday morning class in Rio Hall is a course in Urdu. You can study Thai in Beacon Hall during the Friday morning session</strong>. |

## move-31

What did Rowan Cole and Faith Lott bake for the blind tasting?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Rowan Cole → U26 → pear tart<br>Faith Lott → N59 → ginger loaf | 0,032<br>The entry that Rowan Cole baked for the tasting was a pear tart. Faith Lott brought a ginger loaf to the blind tasting competition. | 0,028<br>The entry that Rowan Cole baked for the tasting was a pear tart. Faith Lott brought a ginger loaf to the blind tasting competition. |
| Первое | Rowan Cole → Y48 → almond cake<br>Faith Lott → N59 → ginger loaf | 0,988<br>The e<strong>ntry that Rowan Cole baked for the tasting was a pear tart</strong>. Faith Lott brought a ginger loaf to the blind tasting competition. | 0,966<br><strong>The entry that Rowan Cole baked for the tasting was a pear tart</strong>. Faith Lott brought a ginger loaf to the blind tasting competition. |
| Второе | Rowan Cole → U26 → pear tart<br>Faith Lott → S13 → plum pie | 0,999<br>The entry that Rowan Cole baked for the tasting was a pear tart. <strong>Faith Lott brought a ginger loaf to the blind tasting competition</strong>. | 0,989<br>The entry that Rowan Cole baked for the tasting was a pear tart. <strong>Faith Lott brought a ginger loaf to the blind tasting competition</strong>. |
| Оба | Rowan Cole → Y48 → almond cake<br>Faith Lott → S13 → plum pie | 1,000<br>The <strong>entry that Rowan Cole baked for the tasting was a pear tart. Faith Lott brought a ginger loaf to the blind tasting competition</strong>. | 0,998<br><strong>The entry that Rowan Cole baked for the tasting was a pear tart. Faith Lott brought a ginger loaf to the blind tasting competition</strong>. |

## move-32

Where do the Sunday boats from Brick Pier and South Quay end their trips?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | South Quay → X67 → Larch Island<br>Brick Pier → W41 → Shell Island | 0,033<br>The Sunday service leaving South Quay ends its journey at Larch Island. The final stop for passengers departing from Brick Pier on Sunday is Shell Island. | 0,021<br>The Sunday service leaving South Quay ends its journey at Larch Island. The final stop for passengers departing from Brick Pier on Sunday is Shell Island. |
| Первое | South Quay → B52 → Hawk Island<br>Brick Pier → W41 → Shell Island | 0,963<br>The Sunday service leaving Sou<strong>th Quay ends its journey at Larch Island</strong>. The final stop for passengers departing from Brick Pier on Sunday is Shell Island. | 0,916<br>The Sund<strong>ay service leaving South Quay ends its journey at Larch Island</strong>. The final stop for passengers departing from Brick Pier on Sunday is Shell Island. |
| Второе | South Quay → X67 → Larch Island<br>Brick Pier → J29 → Fern Island | 0,980<br>The Sunday service leaving South Quay ends its journey at Larch Island. <strong>The</strong> <strong>final stop for passengers departing from Brick Pier on Sunday is Shell Island</strong>. | 0,962<br>The Sunday service leaving South Quay ends its journey at Larch Island. <strong>The final stop for passengers departing from Brick Pier on Sunday is Shell Island</strong>. |
| Оба | South Quay → B52 → Hawk Island<br>Brick Pier → J29 → Fern Island | 0,999<br>The Sunday service leavin<strong>g South Quay ends its journey at Larch Island</strong>. The <strong>fin</strong>al stop for passengers departin<strong>g from Brick Pier on Sunday is Shell Island</strong>. | 0,993<br><strong>The Sunday service leaving South Quay ends its journey at Larch Island. The final stop for passengers departing from Brick Pier on Sunday is Shell Island</strong>. |

## move-33

What wood did the artist use for Singing Bird and Blue Orchard?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Blue Orchard → C72 → maple<br>Singing Bird → W84 → walnut | 0,033<br>The artist carved Blue Orchard from a single piece of maple. The sculpture called Singing Bird was carved out of a block of walnut. | 0,022<br>The artist carved Blue Orchard from a single piece of maple. The sculpture called Singing Bird was carved out of a block of walnut. |
| Первое | Blue Orchard → E31 → cedar<br>Singing Bird → W84 → walnut | 0,995<br>The artist c<strong>arved Blue Orchard from a single piece of maple</strong>. The sculpture called Singing Bird was carved out of a block of walnut. | 0,959<br><strong>The artist carved Blue Orchard from a single piece of maple</strong>. The sculpture called Singing Bird was carved out of a block of walnut. |
| Второе | Blue Orchard → C72 → maple<br>Singing Bird → T59 → birch | 1,000<br>The artist carved Blue Orchard from a single piece of maple. <strong>The sculpture called Singing Bird was carved out of a block of walnut</strong>. | 0,999<br>The artist carved Blue Orchard from a single piece of maple. <strong>The sculpture called Singing Bird was carved out of a block of walnut</strong>. |
| Оба | Blue Orchard → E31 → cedar<br>Singing Bird → T59 → birch | 1,000<br>The <strong>artist carved Blue Orchard from a single piece of maple. The sculpture called Singing Bird was carved out of a block of walnut</strong>. | 1,000<br><strong>The artist carved Blue Orchard from a single piece of maple</strong>. <strong>The sculpture called Singing Bird was carved out of a block of walnut</strong>. |

## move-34

How many points did Sam Hill and Iris Penn score in the archery final?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Sam Hill → P54 → 64<br>Iris Penn → D39 → 58 | 0,030<br>Sam Hill finished the archery final with a total of 64 points. The judges awarded Iris Penn a final score of 58 points. | 0,026<br>Sam Hill finished the archery final with a total of 64 points. The judges awarded Iris Penn a final score of 58 points. |
| Первое | Sam Hill → L87 → 71<br>Iris Penn → D39 → 58 | 0,974<br>Sam Hill finis<strong>hed the archery final with a total of 64 points</strong>. The judges awarded Iris Penn a final score of 58 points. | 0,964<br><strong>Sam Hill finished the archery final with a total of 64 points</strong>. The <strong>judges awarded Iris Penn a final score of 58 points</strong>. |
| Второе | Sam Hill → P54 → 64<br>Iris Penn → M26 → 83 | 1,000<br>Sam Hill finished the archery final with a total of 64 points. <strong>The judges awarded Iris Penn a final score of 58 points</strong>. | 0,975<br>Sam Hill finished the archery final with a total of 64 points. <strong>The judges awarded Iris Penn a final score of 58 points</strong>. |
| Оба | Sam Hill → L87 → 71<br>Iris Penn → M26 → 83 | 1,000<br>Sam Hill finished the archery final w<strong>ith a total of 64</strong> points. <strong>The judges awarded Iris Penn a final score of 58 points</strong>. | 0,996<br><strong>Sam Hill finished the archery final with a total of 64 points</strong>. <strong>The judges awarded Iris Penn a final score of 58 points</strong>. |

## move-35

Who published the first editions of Paper Lions and River Steps?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | River Steps → V69 → Belmont Press<br>Paper Lions → Q84 → Peach Books | 0,033<br>The first edition of River Steps was published by Belmont Press. Peach Books issued the original edition of the novel Paper Lions. | 0,022<br>The first edition of River Steps was published by Belmont Press. Peach Books issued the original edition of the novel Paper Lions. |
| Первое | River Steps → H17 → Acorn House<br>Paper Lions → Q84 → Peach Books | 0,995<br>The firs<strong>t edition of River Steps was published by Belmont Press</strong>. Peach Books issued the original edition of the novel Paper Lions. | 0,928<br><strong>The first edition of River Steps was published by Belmont Press</strong>. Peach Books issued the original edition of the novel Paper Lions. |
| Второе | River Steps → V69 → Belmont Press<br>Paper Lions → A53 → Tern Editions | 1,000<br>The first edition of River Steps was published by Belmont Press. <strong>Peach Books issued the original edition of the novel Paper Lions</strong>. | 0,995<br>The first edition of River Steps was published by Belmont Press. <strong>Peach Books issued the original edition of the novel Paper Lions</strong>. |
| Оба | River Steps → H17 → Acorn House<br>Paper Lions → A53 → Tern Editions | 1,000<br>The fir<strong>st edition of River Steps was published by Belmont Press. Peach Books issued the original edition of the novel Paper Lions</strong>. | 0,998<br><strong>The first edition of River Steps was published by Belmont Press</strong>. <strong>Peach Books issued the original edition of the novel Paper Lions</strong>. |

## move-36

Which spices did Rob Webb and Marta Lane each buy at the souk?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Marta Lane → G23 → saffron<br>Rob Webb → S76 → cardamom | 0,040<br>The spice that Marta Lane bought at the souk was saffron. Rob Webb came back from the market with a packet of cardamom. | 0,028<br>The spice that Marta Lane bought at the souk was saffron. Rob Webb came back from the market with a packet of cardamom. |
| Первое | Marta Lane → Y91 → cinnamon<br>Rob Webb → S76 → cardamom | 0,997<br>The s<strong>pice that Marta Lane bought at the souk was saffron</strong>. Rob Webb came back from the market with a packet of cardamom. | 0,952<br><strong>The spice that Marta Lane bought at the souk was saffron</strong>. Rob Webb came back from the market with a packet of cardamom. |
| Второе | Marta Lane → G23 → saffron<br>Rob Webb → Z45 → nutmeg | 1,000<br>The spice that Marta Lane bought at the souk was saffron. <strong>Rob Webb came back from the market with a packet of cardamom</strong>. | 0,996<br>The spice that Marta Lane bought at the souk was saffron. <strong>Rob Webb came back from the market with a packet of cardamom</strong>. |
| Оба | Marta Lane → Y91 → cinnamon<br>Rob Webb → Z45 → nutmeg | 1,000<br>The <strong>spice that Marta Lane bought at the souk was saffron. Rob Webb came back from the market with a packet of cardamom</strong>. | 0,999<br><strong>The spice that Marta Lane bought at the souk was saffron. Rob Webb came back from the market with a packet of cardamom</strong>. |

## move-37

Which summit does each of the two walks, Fox Trail and Coal Track, reach?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Fox Trail → K32 → Grey Peak<br>Coal Track → N41 → Pike Hill | 0,030<br>Hikers following Fox Trail reach the summit of Grey Peak on this walk. The summit reached by Coal Track is the one known as Pike Hill. | 0,022<br>Hikers following Fox Trail reach the summit of Grey Peak on this walk. The summit reached by Coal Track is the one known as Pike Hill. |
| Первое | Fox Trail → P86 → Sunset Crag<br>Coal Track → N41 → Pike Hill | 0,996<br>Hiker<strong>s following Fox Trail reach the summit of Grey Peak on this walk</strong>. The summit reached by Coal Track is the one known as Pike Hill. | 0,927<br><strong>Hikers following Fox Trail reach the summit of Grey Peak on this walk</strong>. The summit reached by Coal Track is the one known as Pike Hill. |
| Второе | Fox Trail → K32 → Grey Peak<br>Coal Track → R95 → Hope Ridge | 0,999<br>Hikers following Fox Trail reach the summit of Grey Peak on this walk. <strong>The summit reached by Coal Track is the one known as Pike Hill</strong>. | 0,972<br>Hikers following Fox Trail reach the summit of Grey Peak on this walk. <strong>The summit reached by Coal Track is the one known as Pike Hill</strong>. |
| Оба | Fox Trail → P86 → Sunset Crag<br>Coal Track → R95 → Hope Ridge | 1,000<br>Hikers <strong>following Fox Trail reach the summit of Grey Peak on this walk. The summit reached by Coal Track is the one known as Pike Hill</strong>. | 0,991<br><strong>Hikers following Fox Trail reach the summit of Grey Peak on this walk</strong>. <strong>The summit reached by Coal Track is the one known as Pike Hill</strong>. |

## move-38

Where were the bells at Miller House and Dale Farm originally cast?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Dale Farm → B74 → Denmark<br>Miller House → F95 → Belgium | 0,029<br>The original bell at Dale Farm was cast in Denmark according to the foundry records. The bell installed at Miller House came from a foundry in Belgium. | 0,019<br>The original bell at Dale Farm was cast in Denmark according to the foundry records. The bell installed at Miller House came from a foundry in Belgium. |
| Первое | Dale Farm → J36 → Wales<br>Miller House → F95 → Belgium | 0,999<br>The <strong>original bell at Dale Farm was cast in Denmark according to the foundry records</strong>. The bell installed at Miller House came from a foundry in Belgium. | 0,975<br><strong>The original bell at Dale Farm was cast in Denmark according to the foundry records</strong>. The bell installed at Miller House came from a foundry in Belgium. |
| Второе | Dale Farm → B74 → Denmark<br>Miller House → U42 → Italy | 0,999<br>The original bell at Dale Farm was cast in Denmark according to the foundry records. T<strong>he bell installed at Miller House came from a foundry in Belgium</strong>. | 0,945<br>The original bell at Dale Farm was cast in Denmark according to the foundry records. <strong>The bell installed at Miller House came from a foundry in Belgium</strong>. |
| Оба | Dale Farm → J36 → Wales<br>Miller House → U42 → Italy | 1,000<br>The <strong>original bell at Dale Farm was cast in Denmark according to the foundry records. The bell installed at Miller House came from a foundry in Belgium</strong>. | 0,998<br><strong>The original bell at Dale Farm was cast in Denmark according to the foundry records. The bell installed at Miller House came from a foundry in Belgium</strong>. |

## move-39

Where should Ava Stone and Ida Chen report for their oral exams?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Ava Stone → D28 → Room 14<br>Ida Chen → Z63 → Room 22 | 0,031<br>Ava Stone should go to Room 14 for the oral examination. The assigned location for Ida Chen&#x27;s oral exam is Room 22. | 0,020<br>Ava Stone should go to Room 14 for the oral examination. The assigned location for Ida Chen&#x27;s oral exam is Room 22. |
| Первое | Ava Stone → X94 → Room 19<br>Ida Chen → Z63 → Room 22 | 1,000<br>Ava Stone s<strong>hould go to Room 14 for the oral examination</strong>. The assigned location for Ida Chen&#x27;s oral exam i<strong>s Room 2</strong>2. | 0,988<br><strong>Ava Stone should go to Room 14 for the oral examination</strong>. The <strong>assigned location for Ida Chen&#x27;s oral exam is Room 22</strong>. |
| Второе | Ava Stone → D28 → Room 14<br>Ida Chen → C57 → Room 31 | 1,000<br>Ava Stone should go to Room 14 for the oral examination. T<strong>he assigned location for Ida Chen&#x27;s oral exam is Room 22</strong>. | 0,985<br>Ava Stone should go to Room 14 for the oral examination. <strong>The assigned location for Ida Chen&#x27;s oral exam is Room 22</strong>. |
| Оба | Ava Stone → X94 → Room 19<br>Ida Chen → C57 → Room 31 | 1,000<br>Ava Stone <strong>should go to Room 14 for the oral examination. The assigned location for Ida Chen&#x27;s oral exam is Room 22</strong>. | 0,999<br><strong>Ava Stone should go to Room 14 for the oral examination. The assigned location for Ida Chen&#x27;s oral exam is Room 22</strong>. |

## move-40

Who rode Golden Fern and Red Kite in the novice race?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Golden Fern → T37 → Lina Young<br>Red Kite → P91 → Noah Wells | 0,029<br>Lina Young was the jockey on Golden Fern in the novice race. Red Kite was ridden by Noah Wells during the novice race. | 0,034<br>Lina Young was the jockey on Golden Fern in the novice race. Red Kite was ridden by Noah Wells during the novice race. |
| Первое | Golden Fern → H62 → Jamie Drew<br>Red Kite → P91 → Noah Wells | 0,993<br>L<strong>ina Young was the jockey on Golden Fern in the novice race</strong>. Red Kite was ridden by Noah Wells during the novice race. | 0,975<br><strong>Lina Young was the jockey on Golden Fern in the novice race</strong>. Red Kite was ridden by Noah Wells during the novice race. |
| Второе | Golden Fern → T37 → Lina Young<br>Red Kite → L43 → Tara Frost | 0,993<br>Lina Young was the jockey on Golden Fern in the novice race. Re<strong>d Kite was ridden by Noah Wells during the novice race</strong>. | 0,978<br>Lina Young was the jockey on Golden Fern in the novice race. <strong>Red Kite was ridden by Noah Wells during the novice race</strong>. |
| Оба | Golden Fern → H62 → Jamie Drew<br>Red Kite → L43 → Tara Frost | 1,000<br><strong>Lina Young was the jockey on Golden Fern in the novice ra</strong>ce. <strong>Red Kite was ridden by Noah Wells during the novice race</strong>. | 0,997<br><strong>Lina Young was the jockey on Golden Fern in the novice race. Red Kite was ridden by Noah Wells during the novice race</strong>. |

## move-41

What were children making at the Winter Fair and the Autumn Walk workshops?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Winter Fair → M42 → lanterns<br>Autumn Walk → U73 → kites | 0,029<br>At the Winter Fair the children made lanterns during the craft workshop. The craft workshop at the Autumn Walk taught children to make kites. | 0,019<br>At the Winter Fair the children made lanterns during the craft workshop. The craft workshop at the Autumn Walk taught children to make kites. |
| Первое | Winter Fair → G68 → ribbons<br>Autumn Walk → U73 → kites | 0,997<br>At the Win<strong>ter Fair the children made lanterns during the craft workshop</strong>. The craft workshop at the Autumn Walk taught children to make kites. | 0,968<br><strong>At the Winter Fair the children made lanterns during the craft workshop</strong>. The craft workshop at the Autumn Walk taught children to make kites. |
| Второе | Winter Fair → M42 → lanterns<br>Autumn Walk → V19 → flags | 0,999<br>At the Winter Fair the children made lanterns during the craft workshop. <strong>The craft workshop at the Autumn Walk taught children to make kites</strong>. | 0,974<br>At the Winter Fair the children made lanterns during the craft workshop. <strong>The craft workshop at the Autumn Walk taught children to make kites</strong>. |
| Оба | Winter Fair → G68 → ribbons<br>Autumn Walk → V19 → flags | 1,000<br>At t<strong>he Winter Fair the children made lanterns during the craft workshop. The craft workshop at the Autumn Walk taught children to make kites</strong>. | 0,993<br><strong>At the Winter Fair the children made lanterns during the craft workshop</strong>. <strong>The craft workshop at the Autumn Walk taught children to make kites</strong>. |

## move-42

How long are Blue Smoke and Quiet Waters in the documentary series?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Quiet Waters → S52 → 42 minutes<br>Blue Smoke → A46 → 73 minutes | 0,047<br>The documentary Quiet Waters has a running time of 42 minutes. Blue Smoke runs for 73 minutes in the version prepared for this series. | 0,050<br>The documentary Quiet Waters has a running time of 42 minutes. Blue Smoke runs for 73 minutes in the version prepared for this series. |
| Первое | Quiet Waters → N83 → 56 minutes<br>Blue Smoke → A46 → 73 minutes | 0,995<br>The d<strong>ocumentary Quiet Waters has a running time of 42 minutes</strong>. Blue Smoke runs for 73 minutes in the version prepared for this series. | 0,950<br><strong>The documentary Quiet Waters has a running time of 42 minutes</strong>. Blue Smoke runs for 73 minutes in the version prepared for this series. |
| Второе | Quiet Waters → S52 → 42 minutes<br>Blue Smoke → K27 → 88 minutes | 1,000<br>The documentary Quiet Waters has a running time of 42 minutes. <strong>Blue Smoke runs for 73 minutes in the version prepared for this series</strong>. | 0,987<br>The documentary Quiet Waters has a running time of 42 minutes. <strong>Blue Smoke runs for 73 minutes in the version prepared for this series</strong>. |
| Оба | Quiet Waters → N83 → 56 minutes<br>Blue Smoke → K27 → 88 minutes | 1,000<br>The <strong>documentary Quiet Waters has a running time of 42 minutes. Blue Smoke runs for 73 minutes in the version prepared for this series</strong>. | 0,999<br><strong>The documentary Quiet Waters has a running time of 42 minutes. Blue Smoke runs for 73 minutes in the version prepared for this series</strong>. |

## move-43

What finishes did the decorators use on the fireplaces at Rose Cottage and Garden Flat?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Rose Cottage → E64 → blue tiles<br>Garden Flat → W26 → green marble | 0,033<br>The decorators finished the fireplace at Rose Cottage with blue tiles. The fireplace in Garden Flat was faced with green marble during the renovation. | 0,019<br>The decorators finished the fireplace at Rose Cottage with blue tiles. The fireplace in Garden Flat was faced with green marble during the renovation. |
| Первое | Rose Cottage → Q83 → red bricks<br>Garden Flat → W26 → green marble | 0,991<br>The d<strong>ecorators finished the fireplace at Rose Cottage with blue tiles</strong>. The fireplace in Garden Flat was faced with green marble during the renovation. | 0,923<br><strong>The decorators finished the fireplace at Rose Cottage with blue tiles</strong>. The fireplace in Garden Flat was faced with green marble during the renovation. |
| Второе | Rose Cottage → E64 → blue tiles<br>Garden Flat → J51 → white plaster | 1,000<br>The decorators finished the fireplace at Rose Cottage with blue tiles. T<strong>he fireplace in Garden Flat was faced with green marble during the renovation</strong>. | 0,993<br>The decorators finished the fireplace at Rose Cottage with blue tiles. <strong>The fireplace in Garden Flat was faced with green marble during the renovation</strong>. |
| Оба | Rose Cottage → Q83 → red bricks<br>Garden Flat → J51 → white plaster | 1,000<br>The <strong>decorators finished the fireplace at Rose Cottage with blue tiles. The fireplace in Garden Flat was faced with green marble during the renovation</strong>. | 0,998<br><strong>The decorators finished the fireplace at Rose Cottage with blue tiles</strong>. <strong>The fireplace in Garden Flat was faced with green marble during the renovation</strong>. |

## move-44

Which tournaments did Amber House and Teal House win on sports day?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Teal House → F87 → chess<br>Amber House → J72 → rowing | 0,028<br>Teal House won the chess tournament at the school&#x27;s sports day. The team from Amber House took first place in the rowing tournament. | 0,021<br>Teal House won the chess tournament at the school&#x27;s sports day. The team from Amber House took first place in the rowing tournament. |
| Первое | Teal House → C63 → fencing<br>Amber House → J72 → rowing | 0,988<br>T<strong>eal House won the chess tournament at the school&#x27;s sports day</strong>. The team from Amber House took first place in the rowing tournament. | 0,981<br><strong>Teal House won the chess tournament at the school&#x27;s sports day</strong>. The team from Amber House took first place in the ro<strong>wing</strong> to<strong>urnament</strong>. |
| Второе | Teal House → F87 → chess<br>Amber House → Y34 → cricket | 1,000<br>Teal House won the chess tournament at the school&#x27;s sports day. <strong>The team from Amber House took first place in the rowing tournament</strong>. | 0,998<br>Teal House won the chess tournament at the school&#x27;s sports day. <strong>The team from Amber House took first place in the rowing tournament</strong>. |
| Оба | Teal House → C63 → fencing<br>Amber House → Y34 → cricket | 1,000<br>T<strong>eal House won the chess tournament at the school&#x27;s sports day. The team from Amber House took first place in the rowing tournament</strong>. | 0,999<br><strong>Teal House won the chess tournament at the school&#x27;s sports day</strong>. <strong>The team from Amber House took first place in the rowing tournament</strong>. |

## move-45

On what days do the weekly markets in Spice Lane and Olive Street take place?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Olive Street → L53 → Sunday<br>Spice Lane → D71 → Tuesday | 0,030<br>The weekly street market on Olive Street is held on Sunday. Tuesday is the regular day for the outdoor market in Spice Lane. | 0,023<br>The weekly street market on Olive Street is held on Sunday. Tuesday is the regular day for the outdoor market in Spice Lane. |
| Первое | Olive Street → B39 → Thursday<br>Spice Lane → D71 → Tuesday | 0,993<br>The weekly s<strong>treet market on Olive Street is held on Sunday</strong>. Tuesday is the regular day for the outdoor market in Spice Lane. | 0,784<br><strong>The weekly street market on Olive Street is held on Sunday</strong>. Tuesday is the regular day for the outdoor market in Spice Lane. |
| Второе | Olive Street → L53 → Sunday<br>Spice Lane → P87 → Monday | 0,999<br>The weekly street market on Olive Street is held on Sunday. <strong>Tuesday is the regular day for the outdoor market in Spice Lane</strong>. | 0,965<br>The weekly street market on Olive Street is held on Sunday. <strong>Tuesday is the regular day for the outdoor market in Spice Lane</strong>. |
| Оба | Olive Street → B39 → Thursday<br>Spice Lane → P87 → Monday | 1,000<br>The weekly s<strong>treet market on Olive Street is held on Sunday. Tuesday is the regular day for the outdoor market in Spice Lane</strong>. | 0,987<br><strong>The weekly street market on Olive Street is held on Sunday</strong>. <strong>Tuesday is the regular day for the outdoor market in Spice Lane</strong>. |

## move-46

What subjects did the groups from Cedar Grove and Lime Hill study at science camp?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Cedar Grove → X49 → astronomy<br>Lime Hill → R38 → botany | 0,032<br>At science camp the group from Cedar Grove studied astronomy for the week. The pupils from Lime Hill spent their week at science camp studying botany. | 0,025<br>At science camp the group from Cedar Grove studied astronomy for the week. The pupils from Lime Hill spent their week at science camp studying botany. |
| Первое | Cedar Grove → G12 → geology<br>Lime Hill → R38 → botany | 0,997<br>At s<strong>cience</strong> cam<strong>p the group from Cedar Grove studied astronomy for the week</strong>. The pupils from Lime Hill spent their week at science camp studying botany. | 0,952<br><strong>At science camp the group from Cedar Grove studied astronomy for the week</strong>. The pupils from Lime Hill spent their week at science camp studying botany. |
| Второе | Cedar Grove → X49 → astronomy<br>Lime Hill → V67 → zoology | 0,999<br>At science camp the group from Cedar Grove studied astronomy for the week. <strong>The pupils from Lime Hill spent their week at science camp studying botany</strong>. | 0,970<br>At science camp the group from Cedar Grove studied astronomy for the week. <strong>The pupils from Lime Hill spent their week at science camp studying botany</strong>. |
| Оба | Cedar Grove → G12 → geology<br>Lime Hill → V67 → zoology | 1,000<br>At s<strong>cience</strong> camp t<strong>he group from Cedar Grove studied astronomy for the week. The pupils from Lime Hill spent their week at science camp studying botany</strong>. | 0,994<br><strong>At science camp the group from Cedar Grove studied astronomy for the week. The pupils from Lime Hill spent their week at science camp studying botany</strong>. |

## move-47

What distances did Cloud Crew and Sunrise Crew cover in the charity ride?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Sunrise Crew → V24 → 27 kilometres<br>Cloud Crew → T63 → 19 kilometres | 0,025<br>Sunrise Crew covered a distance of 27 kilometres in the charity ride. The total distance ridden by Cloud Crew during the event was 19 kilometres. | 0,026<br>Sunrise Crew covered a distance of 27 kilometres in the charity ride. The total distance ridden by Cloud Crew during the event was 19 kilometres. |
| Первое | Sunrise Crew → A78 → 35 kilometres<br>Cloud Crew → T63 → 19 kilometres | 0,995<br>Sunrise Crew c<strong>overed a distance of 27 kilometres in the charity ride</strong>. The total distance ridden by Cloud Crew during the event was 19 kilometres. | 0,979<br><strong>Sunrise Crew covered a distance of 27 kilometres in the charity ride</strong>. The total distance ridden by Cloud Crew during the event was 19 kilometres. |
| Второе | Sunrise Crew → V24 → 27 kilometres<br>Cloud Crew → N42 → 46 kilometres | 0,999<br>Sunrise Crew covered a distance of 27 kilometres in the charity ride. <strong>The total distance ridden by Cloud Crew during the event was 19 kilometres</strong>. | 0,980<br>Sunrise Crew covered a distance of 27 kilometres in the charity ride. <strong>The total distance ridden by Cloud Crew during the event was 19 kilometres</strong>. |
| Оба | Sunrise Crew → A78 → 35 kilometres<br>Cloud Crew → N42 → 46 kilometres | 1,000<br>Sunrise Crew c<strong>overed a distance of 27 kilometres in the charity ride. The total distance ridden by Cloud Crew during the event was 19 kilometres</strong>. | 0,999<br><strong>Sunrise Crew covered a distance of 27 kilometres in the charity ride. The total distance ridden by Cloud Crew during the event was 19 kilometres</strong>. |

## move-48

Which instruments did Anna Park and Milo Wood borrow from the music library?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Anna Park → H85 → violin<br>Milo Wood → C96 → flute | 0,033<br>The instrument Anna Park borrowed from the music library was a violin. Milo Wood took a flute out on loan from the music library. | 0,020<br>The instrument Anna Park borrowed from the music library was a violin. Milo Wood took a flute out on loan from the music library. |
| Первое | Anna Park → U37 → cello<br>Milo Wood → C96 → flute | 0,964<br>The instrument <strong>Anna Park borrowed from the music library was a violin</strong>. Milo Wood took a flute out on loan from the music library. | 0,883<br><strong>The instrument Anna Park borrowed from the music library was a violin</strong>. Milo Wood took a flute out on loan from the music library. |
| Второе | Anna Park → H85 → violin<br>Milo Wood → Y21 → trumpet | 0,999<br>The instrument Anna Park borrowed from the music library was a violin. <strong>Milo Wood took a flute out on loan from the music library</strong>. | 0,985<br>The instrument Anna Park borrowed from the music library was a violin. <strong>Milo Wood took a flute out on loan from the music library</strong>. |
| Оба | Anna Park → U37 → cello<br>Milo Wood → Y21 → trumpet | 1,000<br>The instrument <strong>Anna Park borrowed from the music library was a violin. Milo Wood took a flute out on loan from the music library</strong>. | 0,994<br><strong>The instrument Anna Park borrowed from the music library was a violin</strong>. <strong>Milo Wood took a flute out on loan from the music library</strong>. |

## move-49

When were the sailing vessels Swift Star and Little Pearl launched?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Little Pearl → R76 → 1872<br>Swift Star → W95 → 1891 | 0,029<br>The sailing vessel Little Pearl was launched in the year 1872. The records give 1891 as the year Swift Star was launched. | 0,018<br>The sailing vessel Little Pearl was launched in the year 1872. The records give 1891 as the year Swift Star was launched. |
| Первое | Little Pearl → P38 → 1886<br>Swift Star → W95 → 1891 | 0,927<br>The sailing ve<strong>ssel Little Pearl was launched in the year 1872</strong>. The records give 1891 as the year Swift Star was launched. | 0,807<br><strong>The sailing vessel Little Pearl was launched in the year 1872</strong>. The records give 1891 as the year Swift Star was launched. |
| Второе | Little Pearl → R76 → 1872<br>Swift Star → E54 → 1863 | 1,000<br>The sailing vessel Little Pearl was launched in the year 1872. <strong>The records give 1891 as the year Swift Star was launched</strong>. | 0,982<br>The sailing vessel Little Pearl was launched in the year 1872. <strong>The records give 1891 as the year Swift Star was launched</strong>. |
| Оба | Little Pearl → P38 → 1886<br>Swift Star → E54 → 1863 | 1,000<br>The sailing ve<strong>ssel Little Pearl was launched in the year 1872. The records give 1891 as the year Swift Star was launched</strong>. | 0,982<br><strong>The sailing vessel Little Pearl was launched in the year 1872</strong>. <strong>The records give 1891 as the year Swift Star was launched</strong>. |

## move-50

What flowers did Ben Cho and Dora Blake each exhibit at the garden show?

| Ошибка | Данные документов | RAGTruth | Mixed |
| --- | --- | --- | --- |
| Нет | Dora Blake → J73 → peonies<br>Ben Cho → L29 → tulips | 0,030<br>Dora Blake entered a display of peonies in the garden show. The flowers exhibited by Ben Cho at the garden show were tulips. | 0,020<br>Dora Blake entered a display of peonies in the garden show. The flowers exhibited by Ben Cho at the garden show were tulips. |
| Первое | Dora Blake → N54 → dahlias<br>Ben Cho → L29 → tulips | 0,996<br>D<strong>ora Blake entered a display of peonies in the garden show</strong>. The flowers exhibited by Ben Cho at the garden show were tulips. | 0,967<br><strong>Dora Blake entered a display of peonies in the garden show</strong>. The flowers exhibited by Ben Cho at the garden show were tulips. |
| Второе | Dora Blake → J73 → peonies<br>Ben Cho → K86 → roses | 0,999<br>Dora Blake entered a display of peonies in the garden show. <strong>The flowers exhibited by Ben Cho at the garden show were tulips</strong>. | 0,970<br>Dora Blake entered a display of peonies in the garden show. <strong>The flowers exhibited by Ben Cho at the garden show were tulips</strong>. |
| Оба | Dora Blake → N54 → dahlias<br>Ben Cho → K86 → roses | 1,000<br>D<strong>ora Blake entered a display of peonies in the garden show. The flowers exhibited by Ben Cho at the garden show were tulips</strong>. | 0,995<br><strong>Dora Blake entered a display of peonies in the garden show</strong>. <strong>The flowers exhibited by Ben Cho at the garden show were tulips</strong>. |
