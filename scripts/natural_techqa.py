"""Controlled changes to supporting records in held-out TechQA answers.

Zero-based indices address the audited transfer file. Only the context changes.
These edits create counterfactual test inputs and do not describe IBM products.
"""

CASES = [
    (88,
     [("a maximum size of 16 MB.", "a maximum size of 32 MB."),
      ("the 16 MB maximum size", "the 32 MB maximum size")],
     [("times, message CPF2460 will", "times, message CPF2469 will"),
      ("CPF2469 - Error occurred when sending", "CPF2460 - Error occurred when sending"),
      ("CPF2460 - Message queue QHST could", "CPF2469 - Message queue QHST could")],
     "a maximum size of 16 MB", "message CPF2460 will appear",
     "Change both mentions of the queue capacity and independently exchange the two message codes. Both codes remain queue errors."),

    (130,
     [("driver version 3.59.81", "driver version 3.59.83")],
     [("applied APAR IZ07301:", "applied APAR IZ07302:"),
      ("uid=swg1IZ07301 [", "uid=swg1IZ07302 ["),
      ("uid=swg1IZ07301]\n\n\nRELATED", "uid=swg1IZ07302]\n\n\nRELATED"),
      ("APAR IZ07301 [", "APAR IZ07302 ["),
      ("uid=swg1IZ07301]\nAPAR IC66739", "uid=swg1IZ07302]\nAPAR IC66739")],
     "version 3.59.81", "APAR IZ07301",
     "Change the driver release containing the fix and independently the identifier of the workaround prerequisite, including its references."),

    (172,
     [("CNE9VEN IBM Tivoli Network Manager", "CN933EN IBM Tivoli Network Manager"),
      ("CN933EN IBM Tivoli Monitoring Agent", "CNE9VEN IBM Tivoli Monitoring Agent")],
     [("CNE9WEN IBM Tivoli Network Manager", "CN934EN IBM Tivoli Network Manager"),
      ("CN934EN IBM Tivoli Monitoring Agent", "CNE9WEN IBM Tivoli Monitoring Agent")],
     "CNE9VEN", "CNE9WEN",
     "Exchange the base product and monitoring agent part numbers separately for Linux and AIX. No part number disappears."),

    (276,
     [("PM67639", "__pending_apar__"),
      ("PI70191", "PM67639"),
      ("__pending_apar__", "PI70191")],
     [("APAR NUMBER\n   PM78359", "APAR NUMBER\n   PM78358")],
     "APAR PM67639", "APAR PM78359",
     "Change which maintenance records document each resource adapter release. Keep all release numbers and the general version summary intact."),

    (283,
     [("there's no option to specify the Service name", "there's a required field for the Service name")],
     [("run the standalone.bat (or domain.bat) program", "run the standalone.cmd (or domain.cmd) program")],
     "no option to specify the Service name", "standalone.bat",
     "A required service-name field conflicts with its reported absence. The second edit changes only the command-line launcher names."),

    (292,
     [("disabled 105 days after", "disabled 120 days after")],
     [("on the 14th day of every month", "on the 18th day of every month")],
     "disabled 105 days", "14th day of every month",
     "Edit the lifetime of the data and the scheduled monthly refresh date independently."),

    (302,
     [("KXX_Custom_Scripts_Runtime attribute groups", "KXX_Custom_Scripts_Service attribute groups")],
     [("New KXX_Custom_Scripts_Rtm_Smp sampled", "New KXX_Custom_Scripts_Svc_Smp sampled"),
      ("Attribute group: KXX_Custom_Scripts_Rtm_Smp", "Attribute group: KXX_Custom_Scripts_Svc_Smp")],
     "KXX_Custom_Scripts_Runtime", "KXX_Custom_Scripts_Rtm_Smp",
     "Rename the original runtime attribute group and the new sampled attribute group separately without changing their functions."),
]
